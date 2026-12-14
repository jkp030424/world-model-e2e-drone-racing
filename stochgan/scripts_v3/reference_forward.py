"""StochGAN v3 생성기 — numpy만 쓰는 참조 구현 (SkyDreamer 이식용 기준).

이 파일의 목적은 속도가 아니라 **정의**입니다. JAX/Flax로 옮긴 코드가 맞는지
판단할 기준이 되는 한 곳이고, 그래서 numpy 외의 의존성이 없고 연산 순서가
PyTorch 학습 코드와 한 줄씩 대응합니다. `test_vectors.npz`의 출력은 이 파일로
만들었습니다.

구조 (SkyDreamer Appendix B):
    c7s1-32, d64, d128, R128 x 6, u64, u32, c7s1-1, tanh

이식할 때 틀리기 쉬운 네 가지:

  1. 가중치 레이아웃이 **HWIO** (kh, kw, in, out) 입니다. PyTorch의 OIHW를
     export 단계에서 이미 전치해 뒀으니 Flax `nn.Conv`에 그대로 넣으면 됩니다.
  2. 패딩: c7s1·Rk·uk 의 conv 는 **reflect**(폭 k//2), 다운샘플 d64·d128 (3x3
     stride 2) 만 **zero 패딩 1** 입니다 (v3 에서 논문/CycleGAN 대로 바꿈 -- v2 는
     전부 reflect 였음). 섞어 쓰면 테두리 한 줄이 달라집니다.
  3. 업샘플은 **nearest 2배 + 3x3 stride-1 conv** 입니다. ConvTranspose로
     바꾸면 PyTorch와 Flax의 패딩 규약 차이 때문에 출력이 1픽셀 밀립니다.
  4. InstanceNorm(affine=True) == `flax.linen.GroupNorm(num_groups=C)`.
     분산은 **biased** (torch 기본), eps = 1e-5 입니다.

입력은 2채널입니다: 마스크와 노이즈. 둘 다 [-1, 1] 범위입니다.
자세한 형식과 끼울 위치는 README.md 를 보세요.
"""

from __future__ import annotations

import json

import numpy as np

EPS = 1e-5


# --------------------------------------------------------------------------
# 기본 연산
# --------------------------------------------------------------------------

def reflect_pad(x: np.ndarray, p: int) -> np.ndarray:
    """(N,H,W,C) 를 H/W 축만 reflect 로 p 픽셀 패딩."""
    if p == 0:
        return x
    return np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)), mode="reflect")


def conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray,
           stride: int = 1) -> np.ndarray:
    """(N,H,W,Cin) * (kh,kw,Cin,Cout) -> (N,Ho,Wo,Cout). 패딩 없음(미리 할 것).

    커널 위치마다 한 번씩 더하는 방식입니다 -- im2col 보다 느리지만 무엇을
    계산하는지가 코드에 그대로 보이고, 이 파일은 기준이지 런타임이 아닙니다.
    """
    kh, kw, cin, cout = w.shape
    n, h, ww, _ = x.shape
    assert cin == x.shape[-1], f"channel mismatch: {cin} vs {x.shape[-1]}"
    ho = (h - kh) // stride + 1
    wo = (ww - kw) // stride + 1
    out = np.zeros((n, ho, wo, cout), np.float32)
    for i in range(kh):
        for j in range(kw):
            patch = x[:, i:i + ho * stride:stride, j:j + wo * stride:stride, :]
            out += patch @ w[i, j]
    return out + b


def reflect_conv(x, p, w, b, stride=1):
    """학습 코드의 PadConv(mode='reflect'): reflect 패딩 후 conv."""
    return conv2d(reflect_pad(x, p), w, b, stride)


def zero_conv(x, p, w, b, stride=1):
    """학습 코드의 PadConv(mode='constant'): zero 패딩 후 conv (d64, d128)."""
    if p:
        x = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
    return conv2d(x, w, b, stride)


def instance_norm(x: np.ndarray, gamma: np.ndarray,
                  beta: np.ndarray) -> np.ndarray:
    """채널별·샘플별 정규화. 분산은 biased(torch 기본), eps=1e-5."""
    mu = x.mean(axis=(1, 2), keepdims=True)
    var = x.var(axis=(1, 2), keepdims=True)        # biased
    return (x - mu) / np.sqrt(var + EPS) * gamma + beta


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def upsample_nearest2(x: np.ndarray) -> np.ndarray:
    """(N,H,W,C) -> (N,2H,2W,C), nearest. ConvTranspose 로 바꾸지 마세요."""
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)


# --------------------------------------------------------------------------
# 생성기
# --------------------------------------------------------------------------

class Generator:
    """G_flax.npz 를 읽어 forward 를 수행합니다. 키 이름은 export 그대로."""

    def __init__(self, npz_path: str, prefix: str = "G/net."):
        z = np.load(npz_path, allow_pickle=False)
        self.p = {k[len(prefix):]: z[k].astype(np.float32)
                  for k in z.files if k.startswith(prefix)}
        self.meta = json.loads(str(z["_meta"])) if "_meta" in z.files else {}
        self.n_blocks = int(self.meta.get("n_blocks", 6))
        missing = [k for k in ("c7s1_in.conv.weight", "c7s1_out.conv.weight")
                   if k not in self.p]
        if missing:
            raise KeyError(f"{npz_path}: 키가 없습니다 {missing}")

    def _conv_norm_relu(self, h, name, norm, pad, stride=1, zero=False):
        f = zero_conv if zero else reflect_conv
        h = f(h, pad, self.p[f"{name}.conv.weight"], self.p[f"{name}.conv.bias"], stride)
        h = instance_norm(h, self.p[f"{norm}.weight"], self.p[f"{norm}.bias"])
        return relu(h)

    def _residual(self, x, i):
        """Rk: conv-norm-relu, conv-norm, 더하기. 합한 뒤 활성화 없음."""
        h = self._conv_norm_relu(x, f"res.{i}.c1", f"res.{i}.n1", 1)
        h = reflect_conv(h, 1, self.p[f"res.{i}.c2.conv.weight"],
                         self.p[f"res.{i}.c2.conv.bias"])
        h = instance_norm(h, self.p[f"res.{i}.n2.weight"],
                          self.p[f"res.{i}.n2.bias"])
        return x + h

    def _up(self, x, name):
        """uk: nearest 2배 -> 3x3 stride-1 conv -> norm -> relu."""
        h = upsample_nearest2(x)
        h = reflect_conv(h, 1, self.p[f"{name}.conv.conv.weight"],
                         self.p[f"{name}.conv.conv.bias"])
        h = instance_norm(h, self.p[f"{name}.norm.weight"],
                          self.p[f"{name}.norm.bias"])
        return relu(h)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(N,64,64,2) float32 in [-1,1] -> (N,64,64,1) float32 in [-1,1]."""
        x = np.asarray(x, np.float32)
        if x.ndim != 4 or x.shape[-1] != 2:
            raise ValueError(f"입력은 (N,H,W,2) 여야 합니다: {x.shape}")
        h = self._conv_norm_relu(x, "c7s1_in", "n_in", 3)
        h = self._conv_norm_relu(h, "d1", "dn1", 1, stride=2, zero=True)
        h = self._conv_norm_relu(h, "d2", "dn2", 1, stride=2, zero=True)
        for i in range(self.n_blocks):
            h = self._residual(h, i)
        h = self._up(h, "u1")
        h = self._up(h, "u2")
        h = reflect_conv(h, 3, self.p["c7s1_out.conv.weight"],
                         self.p["c7s1_out.conv.bias"])
        return np.tanh(h)


# --------------------------------------------------------------------------
# 입·출력 처리
# --------------------------------------------------------------------------

def make_input(mask01: np.ndarray, noise_pm1: np.ndarray) -> np.ndarray:
    """마스크 {0,1} 와 노이즈 U[-1,1] -> (N,64,64,2) 입력.

    마스크는 x = 2m - 1 로 [-1,1] 로 옮깁니다. tanh 출력과 범위를 맞춰
    항등 사상이 표현 가능하게 하려는 것이고, 학습이 그 규약으로 돼 있습니다.
    """
    m = np.asarray(mask01, np.float32)
    z = np.asarray(noise_pm1, np.float32)
    if m.ndim == 2:
        m, z = m[None], z[None]
    if m.shape != z.shape:
        raise ValueError(f"마스크 {m.shape} 와 노이즈 {z.shape} 모양이 다릅니다")
    return np.stack([m * 2.0 - 1.0, z], axis=-1)


def binarize(y_pm1: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """tanh 출력 [-1,1] -> {0,1} uint8. (y+1)/2 > threshold."""
    return (((np.asarray(y_pm1, np.float32) + 1.0) * 0.5) > threshold
            ).astype(np.uint8)


def despeckle(mask01: np.ndarray, min_neighbours: int = 2) -> np.ndarray:
    """8-이웃 중 흰 픽셀이 min_neighbours 개 미만인 흰 점을 제거합니다.

    3x3 합성곱 한 번과 같습니다 (가운데가 0인 ones(3,3) 커널로 이웃 수를 센 뒤
    임계값). 반복하지 않습니다. 침식·팽창(opening)이 아니므로 이웃이 2개 이상인
    픽셀은 **하나도 바뀌지 않습니다** -- 테두리 밴드는 그대로 남고 고립된 점과
    대각선 쌍만 사라집니다.

    JAX 한 줄 구현은 README.md 의 "후처리" 절에 있습니다.
    """
    m = (np.asarray(mask01) > 0).astype(np.uint8)
    single = m.ndim == 2
    if single:
        m = m[None]
    p = np.pad(m, ((0, 0), (1, 1), (1, 1)))
    n = np.zeros_like(m, np.uint8)
    for di in (0, 1, 2):
        for dj in (0, 1, 2):
            if di == 1 and dj == 1:
                continue                  # 가운데(자기 자신)는 세지 않음
            n = n + p[:, di:di + m.shape[1], dj:dj + m.shape[2]]
    out = (m & (n >= min_neighbours)).astype(np.uint8)
    return out[0] if single else out


def sample_noise(rng: np.random.Generator, shape) -> np.ndarray:
    """U[-1,1] 노이즈. 학습과 같은 분포입니다 (스텝마다 새로 뽑으세요)."""
    return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


# --------------------------------------------------------------------------

def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(
        description="test_vectors.npz 를 이 구현으로 재현해 일치를 확인합니다")
    ap.add_argument("--weights", default="G_flax.npz")
    ap.add_argument("--vectors", default="test_vectors.npz")
    a = ap.parse_args()

    G = Generator(a.weights)
    v = np.load(a.vectors, allow_pickle=False)
    x = make_input(v["mask_in"], v["noise"])
    y = G(x)
    out = binarize(y)

    print(f"가중치   {a.weights}")
    print(f"테스트   {a.vectors}: 입력 {v['mask_in'].shape}")
    dy = float(np.abs(y[..., 0] - v["out_tanh"]).max())
    print(f"tanh 출력 최대 절대 오차   {dy:.3e}")
    flip = int((out[..., 0] != v["out_binary"]).sum())
    print(f"0.5 이진화에서 뒤집힌 픽셀 {flip} / {v['out_binary'].size}")
    ok = flip == 0
    if "out_despeckled" in v.files:
        ds = despeckle(out[..., 0])
        f2 = int((ds != v["out_despeckled"]).sum())
        print(f"후처리 후 뒤집힌 픽셀      {f2} / {v['out_despeckled'].size}")
        ok = ok and f2 == 0
    print("일치" if ok else "불일치 -- 이식을 멈추고 확인하세요")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
