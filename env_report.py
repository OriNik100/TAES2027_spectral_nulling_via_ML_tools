"""
env_report.py - prints everything needed to reproduce the waveform results bit-for-bit.

Run it with the SAME Python / conda environment you used to generate the waveforms:

    python env_report.py

It prints the report and also saves it as env_report.txt next to this script.
Please send back env_report.txt.
"""
import hashlib
import io
import os
import platform
import subprocess
import sys
import contextlib
from datetime import datetime

out = io.StringIO()


def p(*a):
    print(*a)
    print(*a, file=out)


def section(title):
    p()
    p("=" * 70)
    p(title)
    p("=" * 70)


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                              shell=isinstance(cmd, str)).stdout.strip()
    except Exception as e:
        return f"(failed: {e})"


def cpu_name():
    s = platform.system()
    if s == "Windows":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            return platform.processor()
    if s == "Darwin":
        return run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


# ---------------------------------------------------------------- system
section("SYSTEM")
p("Date              :", datetime.now().isoformat(timespec="seconds"))
p("OS                :", platform.platform())
p("Machine           :", platform.machine())
p("CPU               :", cpu_name())
p("Logical cores     :", os.cpu_count())
p("Python            :", sys.version.replace("\n", " "))
p("Python executable :", sys.executable)
p("Conda env         :", os.environ.get("CONDA_DEFAULT_ENV", "(not conda)"))
for v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "MKL_CBWR", "CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED"]:
    p(f"{v:18s}:", os.environ.get(v, "(not set)"))

# ---------------------------------------------------------------- packages
section("PACKAGE VERSIONS")
for name in ["numpy", "scipy", "torch", "matplotlib", "optuna", "sklearn",
             "plotly", "pandas", "jupyter_core", "notebook", "ipykernel", "nbformat"]:
    try:
        m = __import__(name)
        p(f"{name:14s}: {getattr(m, '__version__', '?')}")
    except Exception:
        p(f"{name:14s}: (not installed)")

# ---------------------------------------------------------------- torch details
section("TORCH BUILD / THREADS")
try:
    import torch
    p("torch.version.cuda      :", torch.version.cuda)
    p("cuda available          :", torch.cuda.is_available())
    if torch.cuda.is_available():
        p("GPU                     :", torch.cuda.get_device_name(0))
    p("num threads (intra-op)  :", torch.get_num_threads())
    p("num interop threads     :", torch.get_num_interop_threads())
    p("MKL available           :", torch.backends.mkl.is_available())
    p("oneDNN (mkldnn) enabled :", torch.backends.mkldnn.is_available())
    p("OpenMP available        :", torch.backends.openmp.is_available())
    p("default dtype           :", torch.get_default_dtype())
    p("deterministic algorithms:", torch.are_deterministic_algorithms_enabled())
    p()
    p(torch.__config__.show())
    p(torch.__config__.parallel_info())
except Exception as e:
    p("(torch not available:", e, ")")

# ---------------------------------------------------------------- numpy BLAS
section("NUMPY BUILD (BLAS / LAPACK)")
try:
    import numpy as np
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        np.show_config()
    p(buf.getvalue())
except Exception as e:
    p("(numpy config failed:", e, ")")

# ---------------------------------------------------------------- numeric fingerprint
# The same small float64 computations on a fixed input. If two machines give the same
# hashes, their FFT / matmul / exp / Adam rounding is the same.
section("NUMERIC FINGERPRINT (compare these hashes between computers)")


def h(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


try:
    import numpy as np
    rng = np.random.default_rng(42)
    x = rng.standard_normal(600) + 1j * rng.standard_normal(600)
    M = rng.standard_normal((300, 300))
    p("numpy fft (N=2**14)     :", h(np.fft.fft(x, 2 ** 14)))
    p("numpy matmul 300x300    :", h(M @ M))
    p("numpy exp/sin           :", h(np.exp(1j * np.sin(np.real(x)))))
    np.random.seed(42)
    p("np.random.seed(42) draw :", h(np.random.randn(1000)))
except Exception as e:
    p("(numpy fingerprint failed:", e, ")")

try:
    import torch
    torch.manual_seed(0)
    xt = torch.tensor(x, dtype=torch.complex128)
    Mt = torch.tensor(M, dtype=torch.float64)
    p("torch fft (N=2**14)     :", h(torch.fft.fft(xt, 2 ** 14).numpy()))
    p("torch matmul 300x300    :", h((Mt @ Mt).numpy()))
    p("torch exp(1j*phi)       :", h(torch.exp(1j * torch.sin(xt.real)).numpy()))
    # 200 Adam steps on a spectral loss: closest small stand-in for the waveform optimisation
    phi = torch.zeros(600, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([phi], lr=0.01)
    base = xt / xt.abs()
    for _ in range(200):
        opt.zero_grad()
        S = torch.fft.fft(base * torch.exp(1j * phi), 2 ** 12)
        loss = (S.abs() ** 2)[100:400].sum() + 1e-3 * (phi[1:] - phi[:-1]).pow(2).sum()
        loss.backward()
        opt.step()
    p("torch 200 Adam steps    :", h(phi.detach().numpy()), f"(loss {loss.item():.15e})")
except Exception as e:
    p("(torch fingerprint failed:", e, ")")

# ---------------------------------------------------------------- full package list
section("ALL INSTALLED PACKAGES (pip freeze)")
p(run([sys.executable, "-m", "pip", "freeze"]))
if os.environ.get("CONDA_DEFAULT_ENV"):
    section("CONDA LIST")
    p(run("conda list"))

# ---------------------------------------------------------------- save
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "env_report.txt")
with open(path, "w", encoding="utf-8") as f:
    f.write(out.getvalue())
print()
print("Saved to:", path, " <- please send this file back")
