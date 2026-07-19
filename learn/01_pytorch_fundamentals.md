# PyTorch Fundamentals — A StyleLens Walkthrough

This is a **type-it-yourself** tutorial. Don't copy-paste. Open a new file or a
Python REPL, type each block, run it, and read the "What just happened" note
before moving on. Typing slowly is the point — it's how the API gets into your
fingers.

Everything here uses StyleLens's own world: **clothing crops** and **colors**.
By the end you'll have hand-written the exact machinery that Ultralytics YOLO
hides from you, and you'll be ready to replace the rule-based harmony score in
`scoring.py` with a model you trained yourself.

---

## 0. Why this matters for StyleLens

PyTorch is **already in this project**. Ultralytics YOLO is a PyTorch library —
when you run `best.pt`, you're running PyTorch. You've just never written any of
it by hand. This tutorial fixes that, starting from the smallest piece (a single
number on the GPU) and building up to a tiny network.

Setup. From the repo root, with your virtualenv active:

```bash
pip install torch        # CPU build is fine for everything here
python -c "import torch; print(torch.__version__)"
```

If that prints a version number, you're ready. We'll work in a scratch file so
nothing touches the real app:

```bash
mkdir -p learn
touch learn/scratch.py        # type the code blocks into here, run with: python learn/scratch.py
```

---

## 1. Tensors — the only data structure PyTorch has

A **tensor** is just an n-dimensional array (like NumPy) that can also live on a
GPU and remember how it was computed. Everything in PyTorch — an image, a color,
a model's weights — is a tensor.

StyleLens already thinks in colors as `[R, G, B]` triples. Let's make some.

```python
import torch

# A single navy color as a tensor. dtype=float32 is the deep-learning default.
navy = torch.tensor([0.10, 0.10, 0.44])
print(navy)              # tensor([0.1000, 0.1000, 0.4400])
print(navy.shape)        # torch.Size([3])  -> a 1-D tensor with 3 elements
print(navy.dtype)        # torch.float32
```

Now a whole outfit palette — several colors stacked into a 2-D tensor:

```python
# rows = items in the outfit, columns = R, G, B
palette = torch.tensor([
    [0.10, 0.10, 0.44],   # navy top
    [0.76, 0.70, 0.50],   # camel trousers
    [0.55, 0.00, 0.00],   # burgundy shoes
])
print(palette.shape)     # torch.Size([3, 3])  -> 3 colors, 3 channels each
```

The `.shape` is the single most important thing to track in deep learning. Most
bugs are shape bugs. Say the shape out loud: "three by three — three colors, each
with three channels."

**Tensor math is vectorized** — operations apply to the whole tensor at once, no
loops:

```python
print(palette.mean(dim=0))   # average color across the 3 items -> shape [3]
print(palette.max())         # single brightest channel value across everything
print(palette * 255)         # scale 0-1 floats to 0-255, every element at once
```

`dim=0` means "collapse the rows" (average down each column). `dim=1` would
average across each row. Getting `dim` right is half the battle; experiment:

```python
print(palette.mean(dim=0).shape)   # torch.Size([3])  -> one average color
print(palette.mean(dim=1).shape)   # torch.Size([3])  -> one brightness per item
```

> **What just happened:** you represented StyleLens data as tensors and did
> batch math with no Python loops. A real outfit image is just a bigger tensor:
> shape `[3, H, W]` (channels, height, width). YOLO turns that into boxes; we're
> working with the colors those boxes produce.

---

## 2. Autograd — how a model learns

Here's the one idea that makes deep learning work: PyTorch can **automatically
compute the gradient** (slope) of any computation. If you tell it "this number
is too high," it can tell you which way to nudge every input to bring it down.

Set `requires_grad=True` to ask PyTorch to track a tensor:

```python
import torch

# Pretend this is a "harmony weight" we want to tune.
w = torch.tensor([2.0], requires_grad=True)

# Some made-up loss: how wrong we are. We want this small.
# (Here, loss is smallest when w = 0.5)
loss = (w - 0.5) ** 2

loss.backward()          # <-- compute gradients, automatically
print(w.grad)            # tensor([3.])  -> the slope of loss w.r.t. w at w=2.0
```

`w.grad` tells you: at the current value, the loss rises with `w`, so to shrink
the loss you move `w` in the **negative** gradient direction. That's gradient
descent. Let's do one step by hand:

```python
lr = 0.1                                  # learning rate: step size
with torch.no_grad():                     # don't track this bookkeeping update
    w -= lr * w.grad                      # 2.0 - 0.1*3.0 = 1.7, closer to 0.5
print(w)                                  # tensor([1.7000], requires_grad=True)
```

Now loop it and watch `w` slide toward 0.5 on its own:

```python
w = torch.tensor([2.0], requires_grad=True)
lr = 0.1
for step in range(20):
    loss = (w - 0.5) ** 2
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
    w.grad.zero_()                        # IMPORTANT: gradients accumulate; clear them
    print(f"step {step:2d}  w={w.item():.4f}  loss={loss.item():.4f}")
```

> **What just happened:** you ran the entire learning algorithm by hand. A neural
> network is this exact loop with millions of `w`s instead of one. The
> `w.grad.zero_()` line trips up everyone the first time — PyTorch *adds* new
> gradients to old ones, so you must reset each step.

---

## 3. A real (tiny) model — `nn.Module`

Writing every weight by hand doesn't scale. `torch.nn` gives you layers.
We'll build the smallest useful StyleLens model: **given an outfit's average
color, predict a harmony score from 0 to 1.**

A `Linear` layer computes `output = input @ weights + bias` — and it creates and
tracks those weights for you.

```python
import torch
import torch.nn as nn

class HarmonyNet(nn.Module):
    def __init__(self):
        super().__init__()
        # input: 3 numbers (avg R,G,B). output: 1 number (score).
        self.fc1 = nn.Linear(3, 8)        # 3 -> 8 hidden features
        self.fc2 = nn.Linear(8, 1)        # 8 -> 1 score
        self.act = nn.ReLU()              # non-linearity, lets it learn curves

    def forward(self, x):
        x = self.act(self.fc1(x))         # expand to 8 features, then ReLU
        x = self.fc2(x)                   # squash to a single number
        return torch.sigmoid(x)           # sigmoid -> always between 0 and 1

model = HarmonyNet()
print(model)
```

Run it on the palette's average color. Note we reshape to a **batch** of 1 —
models always expect a batch dimension first:

```python
palette = torch.tensor([
    [0.10, 0.10, 0.44],
    [0.76, 0.70, 0.50],
    [0.55, 0.00, 0.00],
])
avg_color = palette.mean(dim=0, keepdim=True)   # shape [1, 3] -> batch of 1
score = model(avg_color)
print(avg_color.shape, "->", score.item())      # untrained, so it's random-ish
```

> **What just happened:** you defined a network as a class with a `forward`
> method, and PyTorch wired up all the weights and gradient tracking for free.
> The output is meaningless right now — the weights are random. Next we teach it.

---

## 4. The training loop — putting it together

To train, you need: **data** (inputs + correct answers), a **loss function**
(how wrong), and an **optimizer** (does the `w -= lr*grad` step for you).

Let's make a tiny toy dataset using a rule StyleLens already believes:
**muted / low-saturation palettes are "harmonious" (score ~1); loud, fully
saturated ones less so.** We fake labels so you can watch learning happen. (Later
you'd swap in real palettes scored by `scoring.py` or by humans.)

```python
import torch
import torch.nn as nn

torch.manual_seed(0)                      # reproducible randomness

# 200 random average-colors as inputs
X = torch.rand(200, 3)                    # shape [200, 3], values 0-1

# Toy "truth": harmonious if the color is muted (channels close together).
# spread = max channel - min channel. small spread -> high harmony.
spread = X.max(dim=1).values - X.min(dim=1).values
y = (1.0 - spread).unsqueeze(1)           # shape [200, 1], target scores
```

Now the standard four-line training core, wrapped in a loop:

```python
model = nn.Sequential(                    # a quick way to stack layers
    nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid()
)
loss_fn = nn.MSELoss()                                  # mean squared error
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(300):
    pred = model(X)                       # 1. forward: predict scores
    loss = loss_fn(pred, y)               # 2. measure how wrong
    optimizer.zero_grad()                 # 3. clear old gradients
    loss.backward()                       # 4. compute new gradients
    optimizer.step()                      # 5. nudge every weight
    if epoch % 50 == 0:
        print(f"epoch {epoch:3d}  loss={loss.item():.4f}")
```

Those five lines inside the loop are *the* PyTorch ritual — you will type them
for the rest of your life. Memorize the order: forward, loss, zero, backward,
step.

Check that it learned the rule:

```python
muted = torch.tensor([[0.40, 0.45, 0.42]])    # channels close -> should score high
loud  = torch.tensor([[0.95, 0.05, 0.50]])    # big spread     -> should score low
print("muted:", model(muted).item())          # expect close to 1
print("loud: ", model(loud).item())           # expect lower
```

> **What just happened:** you trained a real neural network end to end. The exact
> same loop trains YOLO — Ultralytics just runs it for you over images with a
> fancier model and loss. You now understand what `python train.py` is doing
> under the hood.

---

## 5. Saving and loading — the `.pt` file demystified

That `yolo11n.pt` and `models/best.pt` in the repo? They're just saved tensors.
Here's the whole secret:

```python
torch.save(model.state_dict(), "learn/harmony_toy.pt")   # save the weights

# later / elsewhere:
fresh = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())
fresh.load_state_dict(torch.load("learn/harmony_toy.pt"))
fresh.eval()                              # switch to inference mode
print(fresh(muted).item())               # same answer as the trained model
```

`state_dict()` is just a dictionary mapping layer names to weight tensors. A
`.pt` file is that dictionary pickled to disk. Nothing magic.

> **What just happened:** you now know exactly what a `.pt` file is. `best.pt` is
> the same idea, scaled up: a dictionary of trained tensors.

---

## 6. Where this plugs into StyleLens

You've now built, in miniature, a model that maps **outfit color → harmony
score** — the exact job `scoring.py` does today with hand-written rules. The
natural next project (the "Neural net harmony score" path) is:

1. Generate training data: run the existing pipeline over many images and record
   each palette plus its rule-based score (or collect human scores).
2. Define a real `HarmonyNet` that takes the full palette, not just the average.
3. Train it with the loop from section 4.
4. Save `harmony.pt` and call it from `scoring.py` as an alternative scorer.

That gives you a clean before/after: transparent rules vs. a learned model, on
your own project.

---

## 7. Quick reference — the ritual

```python
pred = model(x)            # forward
loss = loss_fn(pred, y)    # how wrong
optimizer.zero_grad()      # clear gradients (they accumulate!)
loss.backward()            # compute gradients via autograd
optimizer.step()           # update weights
```

Five lines. Everything else is shapes, data, and model architecture. You've now
typed all of it.

---

## Exercises (type these without looking back)

1. Make `palette` have 5 colors instead of 3. What shape is `mean(dim=0)`? Why
   didn't the model code need to change?
2. In section 2, change the learning rate to `1.0`. Does `w` still settle, or
   does it overshoot? Try `0.001` — what goes wrong now?
3. In section 4, print `pred[:5]` and `y[:5]` before and after training. Watch
   the predictions move toward the targets.
4. Add a third `Linear` layer to the model in section 4. Does the loss go lower?

When you've done these, you're ready for the real harmony-net project — just say
the word.
