"""StochGAN v4 생성기 — numpy 만 쓰는 참조 구현 (SkyDreamer/Flax 이식의 기준).

속도가 아니라 **정의**가 목적입니다. 의존성은 numpy 뿐이고, 연산 순서는 PyTorch
학습 코드(v4/models_v4.py)와 한 줄씩 대응합니다. `test_vectors.npz` 는 PyTorch CPU
출력이고, 이 파일로 재현해 일치를 확인합니다.

구조 (SkyDreamer 부록 B, 빈 곳은 CycleGAN 공식 코드):
    c7s1-32, d64, d128, R128 x 6, u64, u32, c7s1-1-tanh

이식할 때 틀리기 쉬운 것:
  1. 가중치는 **HWIO** (kh, kw, in, out). Flax `nn.Conv` 커널에 그대로 넣습니다.
  2. 패딩: c7s1·Rk 는 **reflect** (c7s1 은 3, Rk 는 1). d64·d128 (3x3 stride 2) 는 **zero 1**.
  3. 업샘플 u64·u32 는 **3x3 전치 conv, stride 2** (PyTorch ConvTranspose2d padding=1,
     output_padding=1). npz 의 `*/kernel` 은 이미 Flax `nn.ConvTranspose` 용으로 바꿔 둔 것:
         nn.ConvTranspose(features, (3, 3), strides=(2, 2),
                          padding=((1, 2), (1, 2)), transpose_kernel=False)
     (= 입력 사이에 0 을 끼워 2배로 늘리고, 위·왼쪽 1, 아래·오른쪽 2 를 zero 패딩한 뒤
      일반 3x3 conv. PyTorch 커널을 공간 뒤집기 + (in,out) 그대로 HWIO 로 옮긴 것.)
  4. InstanceNorm 은 **affine 없음** (scale/bias 파라미터 없음). 분산 biased, eps 1e-5.
     Flax: nn.GroupNorm(num_groups=None, group_size=1, use_scale=False, use_bias=False,
           epsilon=1e-5)  -- 채널마다 한 그룹.
  5. 마지막 c7s1-1 뒤에는 IN·ReLU 없이 tanh 만.
"""

from __future__ import annotations

import json

import numpy as np

EPS = 1e-5


def pad(x, p, mode):
    if p == 0:
        return x
    if isinstance(p, int):
        p = (p, p)
    return np.pad(x, ((0, 0), p, p, (0, 0)), mode=mode)


def conv2d(x, w, b, stride=1):
    """(N,H,W,Cin) * (kh,kw,Cin,Cout) -> (N,Ho,Wo,Cout), 패딩 없음."""
    kh, kw, cin, cout = w.shape
    n, h, ww, c = x.shape
    assert c == cin, (c, cin)
    ho, wo = (h - kh) // stride + 1, (ww - kw) // stride + 1
    out = np.zeros((n, ho, wo, cout), np.float32)
    for i in range(kh):
        for j in range(kw):
            out += x[:, i:i + ho * stride:stride, j:j + wo * stride:stride, :] @ w[i, j]
    return out + b


def conv_transpose2(x, w, b):
    """PyTorch ConvTranspose2d(k3, s2, p1, op1) == 0 끼우기 2배 + pad(1,2) + conv(w).
    w 는 export 된 Flax 커널 (kh,kw,in,out) 그대로."""
    n, h, ww, c = x.shape
    z = np.zeros((n, 2 * h - 1, 2 * ww - 1, c), np.float32)
    z[:, ::2, ::2] = x
    return conv2d(pad(z, (1, 2), "constant"), w, b)


def instance_norm(x):
    mu = x.mean(axis=(1, 2), keepdims=True)
    var = x.var(axis=(1, 2), keepdims=True)          # biased
    return (x - mu) / np.sqrt(var + EPS)


def relu(x):
    return np.maximum(x, 0.0)


class Generator:
    """G_flax.npz 를 읽어 forward. 키: c7s1_32, d64, d128, R0..R5/conv1|conv2, u64, u32, c7s1_1."""

    def __init__(self, npz_path):
        z = np.load(npz_path, allow_pickle=False)
        self.p = {k: z[k].astype(np.float32) for k in z.files if not k.startswith("_")}
        self.meta = json.loads(str(z["_meta"])) if "_meta" in z.files else {}
        self.n_blocks = int(self.meta.get("n_blocks", 6))

    def k(self, name):
        return self.p[f"{name}/kernel"], self.p[f"{name}/bias"]

    def __call__(self, x):
        """(N,64,64,2) float32 [-1,1] -> (N,64,64,1) float32 [-1,1]."""
        x = np.asarray(x, np.float32)
        if x.ndim != 4 or x.shape[-1] != 2:
            raise ValueError(f"입력은 (N,H,W,2): {x.shape}")
        h = relu(instance_norm(conv2d(pad(x, 3, "reflect"), *self.k("c7s1_32"))))
        h = relu(instance_norm(conv2d(pad(h, 1, "constant"), *self.k("d64"), stride=2)))
        h = relu(instance_norm(conv2d(pad(h, 1, "constant"), *self.k("d128"), stride=2)))
        for i in range(self.n_blocks):
            r = relu(instance_norm(conv2d(pad(h, 1, "reflect"), *self.k(f"R{i}/conv1"))))
            r = instance_norm(conv2d(pad(r, 1, "reflect"), *self.k(f"R{i}/conv2")))
            h = h + r                                   # 더한 뒤 활성화 없음
        h = relu(instance_norm(conv_transpose2(h, *self.k("u64"))))
        h = relu(instance_norm(conv_transpose2(h, *self.k("u32"))))
        return np.tanh(conv2d(pad(h, 3, "reflect"), *self.k("c7s1_1")))


def make_input(mask01, noise_pm1):
    """마스크 {0,1} (또는 {0,255}) + 노이즈 U[-1,1] -> (N,64,64,2). 마스크는 2m-1."""
    m = (np.asarray(mask01) > 0).astype(np.float32)
    z = np.asarray(noise_pm1, np.float32)
    if m.ndim == 2:
        m, z = m[None], z[None]
    if m.shape != z.shape:
        raise ValueError(f"마스크 {m.shape} / 노이즈 {z.shape}")
    return np.stack([m * 2.0 - 1.0, z], axis=-1)


def binarize(y_pm1, threshold=0.5):
    """tanh 출력 -> {0,1} uint8: (y+1)/2 > 0.5. {0,255} 가 필요하면 *255."""
    return (((np.asarray(y_pm1, np.float32) + 1.0) * 0.5) > threshold).astype(np.uint8)


def sample_noise(rng, shape):
    """U[-1,1], 프레임마다 새로 뽑습니다."""
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="test_vectors.npz 를 재현해 일치 확인")
    ap.add_argument("--weights", default="G_flax.npz")
    ap.add_argument("--vectors", default="test_vectors.npz")
    a = ap.parse_args()
    G = Generator(a.weights)
    v = np.load(a.vectors, allow_pickle=False)
    y = G(make_input(v["mask_in"], v["noise"]))[..., 0]
    dy = float(np.abs(y - v["out_tanh"]).max())
    flip = int((binarize(y) != v["out_binary"]).sum())
    print(f"입력 {v['mask_in'].shape}  tanh 최대 절대 오차 {dy:.3e}  "
          f"이진화 뒤집힌 픽셀 {flip} / {v['out_binary'].size}")
    print("일치" if flip == 0 else "불일치 -- 이식을 멈추고 확인하세요")
    raise SystemExit(0 if flip == 0 else 1)


if __name__ == "__main__":
    main()
