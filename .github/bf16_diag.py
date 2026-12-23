import os, subprocess, sys
OPS = {
    "linear": "F.linear(r(4,16), r(8,16))",
    "linear_big": "F.linear(r(2,64,256), r(512,256), r(512))",
    "matmul": "r(16,16) @ r(16,16)",
    "bmm": "torch.bmm(r(2,8,16), r(2,16,8))",
    "sdpa": "F.scaled_dot_product_attention(r(1,2,8,16), r(1,2,8,16), r(1,2,8,16))",
    "conv2d": "F.conv2d(r(1,4,8,8), r(4,4,3,3))",
    "rms_norm": "F.rms_norm(r(4,16), (16,), r(16))",
    "add_mul": "r(64)*r(64)+r(64)",
    "cast": "r(64).float().bfloat16()",
}
def run(code, **env):
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, **env})
    return p
if __name__ == "__main__":
    info = run("import torch;print(torch.backends.cpu.get_cpu_capability(), torch.backends.mkldnn.is_available());import torch.cpu as c;print({n:getattr(c,n)() for n in dir(c) if n.startswith(('_is_','is_')) and callable(getattr(c,n)) and ('avx' in n or 'amx' in n or 'vnni' in n)});print(torch.__config__.show())")
    print(subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip()); print(info.stdout, info.stderr[-500:])
    settings = {"default": {}, "ISA=AVX512_CORE_VNNI": {"ONEDNN_MAX_CPU_ISA": "AVX512_CORE_VNNI"}, "ISA=AVX512_CORE_BF16": {"ONEDNN_MAX_CPU_ISA": "AVX512_CORE_BF16"}, "ISA=AVX512_CORE_FP16": {"ONEDNN_MAX_CPU_ISA": "AVX512_CORE_FP16"}, "ISA=AVX2": {"ONEDNN_MAX_CPU_ISA": "AVX2"}, "ATEN=avx2": {"ATEN_CPU_CAPABILITY": "avx2"}, "mkldnn off": {"OFF": "1"}}
    for dtype in ("bfloat16", "float16"):
        for name, env in settings.items():
            res = {}
            for op, expr in OPS.items():
                p = run(f"import os,torch,torch.nn.functional as F\nif os.environ.get('OFF'): torch.backends.mkldnn.set_flags(False)\nr=lambda *s: torch.randn(*s).to(torch.{dtype})\n{expr}")
                res[op] = "ok" if p.returncode == 0 else hex(p.returncode & 0xFFFFFFFF)
            bad = {k: v for k, v in res.items() if v != "ok"}
            print(f"{dtype:9} {name:24} {'all ok' if not bad else bad}", flush=True)
    p = run("import torch,torch.nn.functional as F\nr=lambda *s: torch.randn(*s).bfloat16()\nF.linear(r(4,16), r(8,16))", ONEDNN_VERBOSE="all")
    print("verbose linear:", p.returncode, p.stdout[-2500:])
