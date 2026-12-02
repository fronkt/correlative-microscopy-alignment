"""AWS launcher for Study 8 (Arm 8): Round-7 Tribunal v8 GPU baselines, R09/R10/R12/R16/R17/R19/R20/R30.

Runs ALL 6 matchers (minima_sp_lg, minima_loftr, matchanything, romav2, ma_roma, minima_roma) on
a single GPU instance (preferring g6e.xlarge L40S 48 GB / g6.2xlarge L4 24 GB) with strict
pre-inspection immutability (`src/cma/` unchanged vs `ef69de6`, `scripts/v7_detectors.py` unchanged vs `27b3084`).

Usage:
  python scripts/aws_arm8_launch.py --tag immi-arm8-v1 --cap-usd 3.5
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

PROFILE = "83sciences-research"
REGION = "us-east-1"
VPC_ID = "vpc-077d401cf1d70dd26"
RATES = {
    "g6e.xlarge": 1.861,
    "g6e.2xlarge": 2.242,
    "g6.4xlarge": 1.323,
    "g6.2xlarge": 0.978,
    "g5.4xlarge": 1.624,
    "g5.2xlarge": 1.212,
    "g6.xlarge": 0.805,
    "g5.xlarge": 1.006,
}
PUB_KEY = r"C:\Users\frank\.ssh\id_ed25519.pub"
PRIV_KEY = r"C:\Users\frank\.ssh\id_ed25519"
WORKTREE = pathlib.Path(__file__).resolve().parents[1]
BRANCH = "immi-qc"
FROZEN_CMA_COMMIT = "ef69de6"
FROZEN_V7_COMMIT = "27b3084"
LOCAL_RES = WORKTREE / "results" / "arm8"
EXT_TAR = pathlib.Path(r"D:\correlative-microscopy\arm3_external.tar.gz")
EXT_SHA256 = "6016f8e125076cec768b3fb843ddcff37c0f4c6e4bf2b52d411d71a90cfce8f2"
ARM6_TAR = pathlib.Path(r"D:\correlative-microscopy\arm6_bundle.tar.gz")
ARM6_SHA_FILE = pathlib.Path(r"D:\correlative-microscopy\arm6_bundle.tar.sha256")
EBC_TAR = pathlib.Path(r"D:\correlative-microscopy\ebc_24.tar.gz")
EBC_SHA_FILE = pathlib.Path(r"D:\correlative-microscopy\ebc_24.tar.sha256")
FORDATIS_URL = "https://fordatis.fraunhofer.de/bitstream/fordatis/478/1/AmalgaMatch_Dataset.zip"
FORDATIS_BYTES = 4228037938
BACKBONES = ["minima_sp_lg", "minima_loftr", "matchanything", "romav2", "ma_roma", "minima_roma"]
MODULES = ("8a_real_cgt", "8b_velox_am187", "8c_edge_ebc_nist", "8d_diag_synth")

SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=20",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=4",
    "-i", PRIV_KEY,
]
STATE_FILE: pathlib.Path | None = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def keep_awake(on: bool = True) -> None:
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))
    except Exception:
        pass


def save(state: dict) -> None:
    assert STATE_FILE is not None
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def aws(*args, parse_json: bool = True):
    cmd = ["aws", "--profile", PROFILE, "--region", REGION, *args] + (["--output", "json"] if parse_json else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "MSYS_NO_PATHCONV": "1"})
    if r.returncode != 0:
        raise RuntimeError(f"aws {' '.join(args[:2])} failed ({r.returncode}): {r.stderr.strip()}")
    return json.loads(r.stdout) if parse_json and r.stdout.strip() else r.stdout.strip()


def ssh_stream(ip: str, script: str, check: bool = True) -> tuple[int, str]:
    p = subprocess.Popen(
        ["ssh", *SSH_OPTS, f"ubuntu@{ip}", "bash", "-s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    assert p.stdin is not None and p.stdout is not None
    p.stdin.write(script.replace("\r\n", "\n").encode("utf-8"))
    p.stdin.close()
    out = []
    for raw in p.stdout:
        line = raw.decode("utf-8", errors="replace")
        sys.stdout.write(line)
        sys.stdout.flush()
        out.append(line)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"ssh exited {rc}")
    return rc, "".join(out)


def ssh_quick(ip: str, cmd: str, timeout: int = 60) -> tuple[int, str, str]:
    r = subprocess.run(["ssh", *SSH_OPTS, f"ubuntu@{ip}", cmd], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def scp_pull(ip: str, remote: str, local: pathlib.Path, check: bool = False) -> bool:
    local = pathlib.Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["scp", *SSH_OPTS, f"ubuntu@{ip}:{remote}", str(local)], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"scp {remote} failed: {r.stderr.strip()}")
    return r.returncode == 0


def expected_files_for_bb(bb: str, mods: set[str]) -> list[str]:
    files = []
    if "8a_real_cgt" in mods:
        files.append(f"arm8_{bb}_8a_real_cgt.csv")
    if "8b_velox_am187" in mods:
        files.append(f"arm8_{bb}_8b_velox_am187.csv")
        if bb in ("ma_roma", "romav2", "minima_roma"):
            files.append(f"arm8_{bb}_8b_dense_qc.csv")
            files.append(f"arm8_{bb}_8b_gric_thin.csv")
    if "8c_edge_ebc_nist" in mods:
        files.append(f"arm8_{bb}_8c_edge_ebc_nist.csv")
    if "8d_diag_synth" in mods:
        files.append(f"arm8_{bb}_8d_synth_ms1600.csv")
        if bb in ("matchanything", "minima_loftr"):
            files.append(f"arm8_{bb}_8d_scale_sweep.csv")
    return files


def teardown(state: dict) -> None:
    log("TEARDOWN")
    iid, ip = state.get("instance_id"), state.get("public_ip")
    api_ok = True
    if iid:
        try:
            aws("ec2", "terminate-instances", "--instance-ids", iid)
            aws("ec2", "wait", "instance-terminated", "--instance-ids", iid, parse_json=False)
            log(f"terminated {iid}")
        except Exception as e:
            api_ok = False
            log(f"terminate via API failed ({e}); shutting down over SSH")
            if ip:
                try:
                    ssh_quick(ip, "sudo shutdown -h now", timeout=30)
                except Exception as e2:
                    log(f"SSH shutdown failed too: {e2}. Hard cap still terminates instance.")
    for kind, ident in (("sg", state.get("sg_id")), ("key", state.get("key_name"))):
        if not ident:
            continue
        done = False
        for _ in range(8 if api_ok else 1):
            try:
                if kind == "sg":
                    aws("ec2", "delete-security-group", "--group-id", ident, parse_json=False)
                else:
                    aws("ec2", "delete-key-pair", "--key-name", ident, parse_json=False)
                done = True
                break
            except Exception:
                time.sleep(5)
        state.setdefault("leftovers", {})[kind] = None if done else ident
    state["torn_down"] = True
    save(state)


def provision_and_launch_script(backbones: list[str], modules: str, arm6_sha: str, ebc_sha: str) -> str:
    bb_list = " ".join(backbones)
    return f"""
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h / /home/ubuntu

if [ -f /opt/pytorch/bin/activate ]; then
  source /opt/pytorch/bin/activate
elif [ -f /opt/conda/etc/profile.d/conda.sh ]; then
  source /opt/conda/etc/profile.d/conda.sh
  conda activate pytorch || true
fi
if ! python -c "import sys; assert sys.version_info >= (3, 11)" 2>/dev/null; then
  source /opt/conda/etc/profile.d/conda.sh
  conda create -y -q -n arm8 python=3.12
  conda activate arm8
  pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
fi
PYBIN=$(which python)
echo "$PYBIN" > /home/ubuntu/arm8_pybin

cd /home/ubuntu
rm -rf cma && git clone -q -b {BRANCH} /tmp/cma.bundle cma
cd /home/ubuntu/cma && git log --oneline -1

"$PYBIN" -m pip freeze | grep -iE '^(torch|nvidia-|triton)' > /tmp/torch-constraints.txt || true
NVIDIA_LIBS=$("$PYBIN" -c 'import glob, site, os; ds=sorted(set(os.path.dirname(p) for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, "nvidia", "*", "lib", "*.so*")))); print(":".join(ds))')
if [ -n "$NVIDIA_LIBS" ]; then
  export LD_LIBRARY_PATH="$NVIDIA_LIBS:/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}}"
fi
if ! "$PYBIN" -c "import torch, torch.nn.functional as F; y=F.conv2d(torch.randn(1,3,64,64,device='cuda'), torch.randn(8,3,3,3,device='cuda')); torch.cuda.synchronize(); print('CUDNN_PRE_OK', y.shape)"; then
  "$PYBIN" -m venv /home/ubuntu/venv-arm8
  source /home/ubuntu/venv-arm8/bin/activate
  PYBIN=$(which python)
  echo "$PYBIN" > /home/ubuntu/arm8_pybin
  "$PYBIN" -m pip install -q --upgrade pip
  "$PYBIN" -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
  NVIDIA_LIBS=$("$PYBIN" -c 'import glob, site, os; ds=sorted(set(os.path.dirname(p) for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, "nvidia", "*", "lib", "*.so*")))); print(":".join(ds))')
  export LD_LIBRARY_PATH="$NVIDIA_LIBS:/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}}"
  "$PYBIN" -m pip freeze | grep -iE '^(torch|nvidia-|triton)' > /tmp/torch-constraints.txt || true
fi

"$PYBIN" -m pip install -q --upgrade pip
"$PYBIN" -m pip install -q -c /tmp/torch-constraints.txt -e ".[dev]" kornia romatch transformers safetensors huggingface_hub pillow scipy scikit-image vismatch pandas tifffile rapidocr-onnxruntime
"$PYBIN" -m pip uninstall -y -q opencv-python || true
"$PYBIN" -m pip install -q --force-reinstall --no-deps "opencv-python-headless==4.13.0.92"

NVIDIA_LIBS=$("$PYBIN" -c 'import glob, site, os; ds=sorted(set(os.path.dirname(p) for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, "nvidia", "*", "lib", "*.so*")))); print(":".join(ds))')
if [ -n "$NVIDIA_LIBS" ]; then
  export LD_LIBRARY_PATH="$NVIDIA_LIBS:/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}}"
fi
echo "${{LD_LIBRARY_PATH:-}}" > /home/ubuntu/arm8_ld_library_path

export PYTHONPATH=/home/ubuntu/cma/src
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/home/ubuntu/hf_cache
export TORCH_HOME=/home/ubuntu/torch_cache
mkdir -p "$HF_HOME" "$TORCH_HOME" /home/ubuntu/arm8-out/smoke /home/ubuntu/arm8-out/csv

"$PYBIN" -c "import torch, torch.nn.functional as F, cv2, vismatch, tifffile; from rapidocr_onnxruntime import RapidOCR; y=F.conv2d(torch.randn(1,3,64,64,device='cuda'), torch.randn(8,3,3,3,device='cuda')); torch.cuda.synchronize(); print('ARM8_ENV_OK', torch.__version__, torch.cuda.get_device_name(0))"

# Verify & unpack data tarballs + fetch AmalgaMatch
echo "{EXT_SHA256}  /tmp/arm3_external.tar.gz" | sha256sum -c -
echo "{arm6_sha}  /tmp/arm6_bundle.tar.gz" | sha256sum -c -
echo "{ebc_sha}  /tmp/ebc_24.tar.gz" | sha256sum -c -
mkdir -p /home/ubuntu/data
tar -xzf /tmp/arm3_external.tar.gz -C /home/ubuntu/data
tar -xzf /tmp/arm6_bundle.tar.gz -C /home/ubuntu/data
tar -xzf /tmp/ebc_24.tar.gz -C /home/ubuntu/data
rm -f /tmp/arm3_external.tar.gz /tmp/arm6_bundle.tar.gz /tmp/ebc_24.tar.gz

mkdir -p /home/ubuntu/data/AmalgaMatch
ZIP=/home/ubuntu/data/AmalgaMatch_Dataset.zip
for attempt in 1 2 3 4; do
  curl -fL -C - --retry 5 --retry-delay 10 --max-time 900 -o "$ZIP" "{FORDATIS_URL}" && break
  sleep 10
done
SZ=$(stat -c%s "$ZIP" 2>/dev/null || echo 0)
echo "AmalgaMatch zip size: $SZ (expected {FORDATIS_BYTES})"
[ "$SZ" -eq {FORDATIS_BYTES} ]
python -m zipfile -e "$ZIP" /home/ubuntu/data/AmalgaMatch
rm -f "$ZIP"

# Gate: 1-pair GPU smoke across ALL 6 backbones
for bb in {bb_list}; do
  echo "=== ARM8 SMOKE GATE: $bb ==="
  "$PYBIN" scripts/run_arm8.py --backbone "$bb" --device cuda --modules {modules} --limit 1 \\
    --arm6-data /home/ubuntu/data/arm6_data \\
    --ebc-data /home/ubuntu/data/ebc_24 \\
    --amalgamatch-root /home/ubuntu/data/AmalgaMatch \\
    --external-root /home/ubuntu/data/arm3_external \\
    --out-dir "/home/ubuntu/arm8-out/smoke/$bb"
  "$PYBIN" - "$bb" <<'PY'
import csv, sys, pathlib
bb = sys.argv[1]
d = pathlib.Path(f"/home/ubuntu/arm8-out/smoke/{{bb}}")
csvs = list(d.glob("*.csv"))
assert len(csvs) >= 1, f"{{bb}}: no smoke CSVs"
for p in csvs:
    rows = list(csv.DictReader(p.open(newline="", encoding="utf-8")))
    assert len(rows) >= 1, f"{{bb}} {{p.name}}: empty"
    bad = [r for r in rows if r.get("error_kind") == "infrastructure"]
    assert not bad, f"{{bb}} {{p.name}} INFRA: {{bad[0].get('error')}}"
print(f"ARM8 SMOKE OK {{bb}} ({{len(csvs)}} CSVs)")
PY
done
echo "ALL_ARM8_SMOKE_GATES_PASS"

cat > /home/ubuntu/run_arm8_campaign.sh << 'RUNEOF'
#!/bin/bash
set -uo pipefail
PYBIN=$(cat /home/ubuntu/arm8_pybin)
export PATH="$(dirname "$PYBIN"):$PATH"
LD_SAVED=$(cat /home/ubuntu/arm8_ld_library_path 2>/dev/null || true)
if [ -n "$LD_SAVED" ]; then
  export LD_LIBRARY_PATH="$LD_SAVED"
fi
export PYTHONPATH=/home/ubuntu/cma/src
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/home/ubuntu/hf_cache
export TORCH_HOME=/home/ubuntu/torch_cache
cd /home/ubuntu/cma
OUT=/home/ubuntu/arm8-out

for bb in {bb_list}; do
  echo "ARM8_BB_START $bb $(date -Iseconds)"
  "$PYBIN" scripts/run_arm8.py --backbone "$bb" --device cuda --modules {modules} \\
    --arm6-data /home/ubuntu/data/arm6_data \\
    --ebc-data /home/ubuntu/data/ebc_24 \\
    --amalgamatch-root /home/ubuntu/data/AmalgaMatch \\
    --external-root /home/ubuntu/data/arm3_external \\
    --out-dir "$OUT/csv" > "$OUT/$bb.log" 2>&1
  RC=$?
  echo "ARM8_BB_DONE $bb rc=$RC $(date -Iseconds)"
done

tar -czf /home/ubuntu/arm8-out.tar.gz -C /home/ubuntu arm8-out
sha256sum /home/ubuntu/arm8-out.tar.gz > /home/ubuntu/arm8-out.sha256
echo "ARM8_ALL_DONE $(cat /home/ubuntu/arm8-out.sha256)"
for i in $(seq 1 180); do [ -f /home/ubuntu/PULLED ] && exit 0; sleep 30; done
sudo shutdown -h now
RUNEOF
chmod +x /home/ubuntu/run_arm8_campaign.sh
nohup setsid /home/ubuntu/run_arm8_campaign.sh </dev/null >/home/ubuntu/arm8-out/campaign.log 2>&1 &
echo "DETACHED_ARM8_LAUNCH_OK"
"""


def monitor(
    ip: str, run_dir: pathlib.Path, raw_dir: pathlib.Path,
    mods: set[str], backbones: list[str], tag: str, sg_id: str | None = None,
) -> bool:
    seen, pulled, fails, ticks = 0, set(), 0, 0
    while True:
        for _ in range(6):
            if (run_dir / "STOP").exists():
                log("STOP file detected; exiting monitor (teardown follows)")
                return False
            time.sleep(10)
        ticks += 1
        try:
            rc, out, err = ssh_quick(ip, "cat /home/ubuntu/arm8-out/campaign.log 2>/dev/null || true")
            if rc != 0:
                raise RuntimeError(err.strip())
            fails = 0
        except Exception as e:
            fails += 1
            log(f"monitor ssh miss #{fails}: {e}")
            if fails in (3, 8) and sg_id:
                try:
                    cur_ip = urllib.request.urlopen("https://checkip.amazonaws.com", timeout=10).read().decode().strip()
                    aws("ec2", "authorize-security-group-ingress", "--group-id", sg_id, "--protocol", "tcp", "--port", "22", "--cidr", f"{cur_ip}/32", parse_json=False)
                except Exception:
                    pass
            if fails >= 15:
                raise RuntimeError("lost SSH for 15 min; hard cap will terminate box")
            continue

        lines = out.splitlines()
        for ln in lines[seen:]:
            log(f"[REMOTE] {ln}")
            if ln.startswith("ARM8_BB_DONE "):
                bb = ln.split()[1]
                for fn in expected_files_for_bb(bb, mods):
                    scp_pull(ip, f"/home/ubuntu/arm8-out/csv/{fn}", LOCAL_RES / fn)
                scp_pull(ip, "/home/ubuntu/arm8-out/csv/arm8_r30_ocr_timing.json", LOCAL_RES / "arm8_r30_ocr_timing.json")
                scp_pull(ip, f"/home/ubuntu/arm8-out/{bb}.log", run_dir / f"{bb}.log")
                log(f"PULLED backbone={bb}")
                pulled.add(bb)
        seen = len(lines)

        if any(ln.startswith("ARM8_ALL_DONE") for ln in lines):
            for bb in backbones:
                for fn in expected_files_for_bb(bb, mods):
                    scp_pull(ip, f"/home/ubuntu/arm8-out/csv/{fn}", LOCAL_RES / fn)
            scp_pull(ip, "/home/ubuntu/arm8-out/csv/arm8_r30_ocr_timing.json", LOCAL_RES / "arm8_r30_ocr_timing.json")
            tar_nm = f"arm8-out-{tag}.tar.gz"
            sha_nm = f"arm8-out-{tag}.sha256"
            ok_sha = scp_pull(ip, "/home/ubuntu/arm8-out.sha256", raw_dir / sha_nm)
            ok_tar = scp_pull(ip, "/home/ubuntu/arm8-out.tar.gz", raw_dir / tar_nm)
            if ok_sha and ok_tar:
                expected = (raw_dir / sha_nm).read_text(encoding="utf-8").split()[0]
                actual = hashlib.sha256((raw_dir / tar_nm).read_bytes()).hexdigest()
                if expected != actual:
                    raise RuntimeError(f"{tar_nm} sha256 mismatch: {actual} != {expected}")
                log(f"VERIFIED {tar_nm} sha256={actual}")
                ssh_quick(ip, "touch /home/ubuntu/PULLED")
                return True
            return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="immi-arm8-v1")
    ap.add_argument("--backbones", default=",".join(BACKBONES))
    ap.add_argument("--modules", default=",".join(MODULES))
    ap.add_argument("--instances", default="g6e.xlarge,g6.2xlarge,g5.2xlarge,g6.4xlarge,g5.4xlarge,g6.xlarge,g5.xlarge")
    ap.add_argument("--cap-usd", type=float, default=3.5)
    args = ap.parse_args()

    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    mods = {m.strip() for m in args.modules.split(",") if m.strip()}

    global STATE_FILE
    run_dir = pathlib.Path(rf"D:\correlative-microscopy\arm8_aws\{args.tag}")
    raw_dir = pathlib.Path(r"D:\correlative-microscopy\arm8_raw")
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    STATE_FILE = run_dir / "state.json"

    # Immutability guards!
    cma_diff = subprocess.run(["git", "-C", str(WORKTREE), "diff", FROZEN_CMA_COMMIT, "--", "src/cma/"], capture_output=True, text=True, check=True).stdout.strip()
    if cma_diff:
        raise SystemExit(f"src/cma/ differs from frozen commit {FROZEN_CMA_COMMIT}!")
    v7_diff = subprocess.run(["git", "-C", str(WORKTREE), "diff", FROZEN_V7_COMMIT, "--", "scripts/v7_detectors.py"], capture_output=True, text=True, check=True).stdout.strip()
    if v7_diff:
        raise SystemExit(f"scripts/v7_detectors.py differs from frozen commit {FROZEN_V7_COMMIT}!")

    head = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    campaign = ["scripts/run_arm8.py", "scripts/aws_arm8_launch.py", "results/arm7/amalgamatch_187_inventory.csv"]
    dirty = subprocess.run(["git", "-C", str(WORKTREE), "status", "--porcelain", "--", *campaign], capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"Uncommitted Arm 8 campaign files; commit before launch:\n{dirty}")

    if not EXT_TAR.is_file() or hashlib.sha256(EXT_TAR.read_bytes()).hexdigest() != EXT_SHA256:
        raise SystemExit(f"External pool archive {EXT_TAR} missing or sha256 mismatch")
    if not ARM6_TAR.is_file() or not ARM6_SHA_FILE.is_file():
        raise SystemExit(f"Arm 6 bundle {ARM6_TAR} missing")
    if not EBC_TAR.is_file() or not EBC_SHA_FILE.is_file():
        raise SystemExit(f"EBC-24 bundle {EBC_TAR} missing")
    arm6_sha = ARM6_SHA_FILE.read_text(encoding="utf-8").strip().split()[0]
    ebc_sha = EBC_SHA_FILE.read_text(encoding="utf-8").strip().split()[0]

    bundle = run_dir / "cma.bundle"
    subprocess.run(["git", "-C", str(WORKTREE), "bundle", "create", str(bundle), BRANCH], check=True, capture_output=True)

    ident = aws("sts", "get-caller-identity")
    log(f"AWS_OK {ident['Arn']} frozen={head} backbones={backbones} modules={args.modules} cap=${args.cap_usd:.2f}")
    keep_awake(True)
    my_ip = urllib.request.urlopen("https://checkip.amazonaws.com", timeout=15).read().decode().strip()
    ts = time.strftime("%Y%m%d-%H%M%S")
    name = f"cma-immi-{args.tag}-{ts}"
    state = {"frozen": head, "tag": args.tag, "key_name": name, "started": ts, "torn_down": False}
    save(state)

    imgs = aws(
        "ec2", "describe-images", "--owners", "amazon",
        "--filters",
        "Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.* (Ubuntu 24.04)*",
        "Name=state,Values=available",
        "Name=architecture,Values=x86_64",
    )["Images"]
    ami = sorted(imgs, key=lambda x: x["CreationDate"], reverse=True)[0]["ImageId"]
    state["ami"] = ami

    try:
        aws("ec2", "import-key-pair", "--key-name", state["key_name"], "--public-key-material", f"fileb://{PUB_KEY}")
        state["sg_id"] = aws("ec2", "create-security-group", "--group-name", name, "--description", "Temp SSH for CMA IMMI Arm 8", "--vpc-id", VPC_ID)["GroupId"]
        aws("ec2", "authorize-security-group-ingress", "--group-id", state["sg_id"], "--protocol", "tcp", "--port", "22", "--cidr", f"{my_ip}/32", parse_json=False)
        save(state)

        subnets = aws("ec2", "describe-subnets", "--filters", f"Name=vpc-id,Values={VPC_ID}")["Subnets"]
        subnets.sort(key=lambda s: (0 if s["AvailabilityZone"].endswith("a") else 1, s["AvailabilityZone"]))
        bdm = json.dumps([{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 150, "VolumeType": "gp3", "DeleteOnTermination": True}}])

        instances = [(t.strip(), RATES[t.strip()]) for t in args.instances.split(",") if t.strip()]
        for itype, rate in instances:
            cap_minutes = min(3 * 60, int(math.floor(args.cap_usd / rate * 60)))
            tags = json.dumps([{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": name}, {"Key": "Owner", "Value": "frank"}, {"Key": "Purpose", "Value": f"CMA-IMMI-Arm8-{args.tag}"},
            ]}])
            for sub in subnets:
                try:
                    res = aws(
                        "ec2", "run-instances",
                        "--image-id", ami, "--instance-type", itype, "--key-name", state["key_name"],
                        "--security-group-ids", state["sg_id"], "--subnet-id", sub["SubnetId"],
                        "--instance-initiated-shutdown-behavior", "terminate",
                        "--block-device-mappings", bdm, "--tag-specifications", tags,
                        "--user-data", f"#!/bin/bash\nshutdown -h +{cap_minutes}\n",
                    )
                    state.update(instance_id=res["Instances"][0]["InstanceId"], instance_type=itype, rate=rate, cap_minutes=cap_minutes, az=sub["AvailabilityZone"])
                    save(state)
                    log(f"LAUNCHED {state['instance_id']} {itype} {sub['AvailabilityZone']} hard_stop=+{cap_minutes}m")
                    break
                except Exception as e:
                    log(f"TRY {itype} {sub['AvailabilityZone']}: {str(e).splitlines()[-1][:160]}")
            if state.get("instance_id"):
                break
        if not state.get("instance_id"):
            raise RuntimeError("no GPU capacity in us-east-1")

        aws("ec2", "wait", "instance-running", "--instance-ids", state["instance_id"], parse_json=False)
        ip = aws("ec2", "describe-instances", "--instance-ids", state["instance_id"])["Reservations"][0]["Instances"][0]["PublicIpAddress"]
        state["public_ip"] = ip
        save(state)

        for _ in range(40):
            rc, out = ssh_stream(ip, "echo SSH_READY", check=False)
            if rc == 0 and "SSH_READY" in out:
                break
            time.sleep(5)
        else:
            raise RuntimeError("SSH not ready after 200s")

        log("Uploading git bundle, external tarball, Arm 6 bundle, and EBC-24 bundle...")
        subprocess.run(["scp", *SSH_OPTS, str(bundle), f"ubuntu@{ip}:/tmp/cma.bundle"], check=True)
        subprocess.run(["scp", *SSH_OPTS, str(EXT_TAR), f"ubuntu@{ip}:/tmp/arm3_external.tar.gz"], check=True)
        subprocess.run(["scp", *SSH_OPTS, str(ARM6_TAR), f"ubuntu@{ip}:/tmp/arm6_bundle.tar.gz"], check=True)
        subprocess.run(["scp", *SSH_OPTS, str(EBC_TAR), f"ubuntu@{ip}:/tmp/ebc_24.tar.gz"], check=True)

        log("Running provisioning + GPU smoke gate...")
        ssh_stream(ip, provision_and_launch_script(backbones, args.modules, arm6_sha, ebc_sha))
        log("ALL GATES PASSED, detached Arm 8 campaign running; monitoring...")
        ok = monitor(ip, run_dir, raw_dir, mods, backbones, args.tag, sg_id=state.get("sg_id"))
        log(f"ARM8 CAMPAIGN FINISHED ok={ok}")
    finally:
        teardown(state)
        keep_awake(False)


if __name__ == "__main__":
    main()
