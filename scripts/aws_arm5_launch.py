"""AWS launcher for Study 5 (Arm 5): real non-Velox multi-vendor holdout, realistic asymmetric controls,
NIST optical-to-BSE expansion, and end-to-end tau=0.3%-diag QC verification.

Reuses the proven `aws_arm4_launch.py` g6e.xlarge (NVIDIA L40S) workflow:
  - Clones committed `immi-qc` branch from local git bundle (`src/cma/` strictly unchanged from ef69de6).
  - Transfers `arm3_external.tar.gz` (58 pairs) + `arm5_bundle.tar.gz` (29 real pairs, 32 real-bar GT, 40 NIST OM)
    and fetches AmalgaMatch from Fordatis.
  - Foreground Gate 1 (pytest) + Gate 2 (1-pair GPU smoke across all 5 active backbones).
  - Runs 1 backbone per process (`run_arm5.py`), pulls CSVs incrementally, verifies sha256 archive,
    and tears down EC2 + SG + key pair in `finally`.

Usage:
  python scripts/aws_arm5_launch.py --tag immi-arm5-v1 --cap-usd 5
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
RATES = {"g6e.xlarge": 1.861, "g6e.2xlarge": 2.242}
PUB_KEY = r"C:\Users\frank\.ssh\id_ed25519.pub"
PRIV_KEY = r"C:\Users\frank\.ssh\id_ed25519"
WORKTREE = pathlib.Path(__file__).resolve().parents[1]
BRANCH = "immi-qc"
LOCAL_RES = WORKTREE / "results" / "arm5"
EXT_TAR = pathlib.Path(r"D:\correlative-microscopy\arm3_external.tar.gz")
EXT_SHA256 = "6016f8e125076cec768b3fb843ddcff37c0f4c6e4bf2b52d411d71a90cfce8f2"
ARM5_TAR = pathlib.Path(r"D:\correlative-microscopy\arm5_bundle.tar.gz")
ARM5_SHA_FILE = pathlib.Path(r"D:\correlative-microscopy\arm5_bundle.tar.sha256")
FORDATIS_URL = "https://fordatis.fraunhofer.de/bitstream/fordatis/478/1/AmalgaMatch_Dataset.zip"
FORDATIS_BYTES = 4228037938
BACKBONES = ["ma_roma", "minima_roma", "romav2", "minima_loftr", "minima_sp_lg"]
MODULES = ("5b_real", "5b_gt", "5c", "5d", "5e")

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
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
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


def provision_and_launch_script(backbones: list[str], modules: str, arm5_sha: str) -> str:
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
  conda create -y -q -n arm5 python=3.12
  conda activate arm5
  pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
fi
PYBIN=$(which python)
echo "$PYBIN" > /home/ubuntu/arm5_pybin

cd /home/ubuntu
rm -rf cma && git clone -q -b {BRANCH} /tmp/cma.bundle cma
cd /home/ubuntu/cma && git log --oneline -1

"$PYBIN" -m pip freeze | grep -iE '^(torch|nvidia-|triton)' > /tmp/torch-constraints.txt || true
NVIDIA_LIBS=$("$PYBIN" -c 'import glob, site, os; ds=sorted(set(os.path.dirname(p) for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, "nvidia", "*", "lib", "*.so*")))); print(":".join(ds))')
if [ -n "$NVIDIA_LIBS" ]; then
  export LD_LIBRARY_PATH="$NVIDIA_LIBS:/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}}"
fi
if ! "$PYBIN" -c "import torch, torch.nn.functional as F; y=F.conv2d(torch.randn(1,3,64,64,device='cuda'), torch.randn(8,3,3,3,device='cuda')); torch.cuda.synchronize(); print('CUDNN_PRE_OK', y.shape)"; then
  "$PYBIN" -m venv /home/ubuntu/venv-arm5
  source /home/ubuntu/venv-arm5/bin/activate
  PYBIN=$(which python)
  echo "$PYBIN" > /home/ubuntu/arm5_pybin
  "$PYBIN" -m pip install -q --upgrade pip
  "$PYBIN" -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
  NVIDIA_LIBS=$("$PYBIN" -c 'import glob, site, os; ds=sorted(set(os.path.dirname(p) for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, "nvidia", "*", "lib", "*.so*")))); print(":".join(ds))')
  export LD_LIBRARY_PATH="$NVIDIA_LIBS:/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}}"
  "$PYBIN" -m pip freeze | grep -iE '^(torch|nvidia-|triton)' > /tmp/torch-constraints.txt || true
fi

"$PYBIN" -m pip install -q --upgrade pip
"$PYBIN" -m pip install -q -c /tmp/torch-constraints.txt -e ".[dev]" kornia romatch transformers safetensors huggingface_hub pillow scipy scikit-image vismatch pandas
"$PYBIN" -m pip uninstall -y -q opencv-python || true
"$PYBIN" -m pip install -q --force-reinstall --no-deps "opencv-python-headless==4.13.0.92"

NVIDIA_LIBS=$("$PYBIN" -c 'import glob, site, os; ds=sorted(set(os.path.dirname(p) for sp in site.getsitepackages() for p in glob.glob(os.path.join(sp, "nvidia", "*", "lib", "*.so*")))); print(":".join(ds))')
if [ -n "$NVIDIA_LIBS" ]; then
  export LD_LIBRARY_PATH="$NVIDIA_LIBS:/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}}"
fi
echo "${{LD_LIBRARY_PATH:-}}" > /home/ubuntu/arm5_ld_library_path

export PYTHONPATH=/home/ubuntu/cma/src
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/home/ubuntu/hf_cache
export TORCH_HOME=/home/ubuntu/torch_cache
mkdir -p "$HF_HOME" "$TORCH_HOME" /home/ubuntu/arm5-out/smoke /home/ubuntu/arm5-out/csv

"$PYBIN" -c "import torch, torch.nn.functional as F, cv2, vismatch; y=F.conv2d(torch.randn(1,3,64,64,device='cuda'), torch.randn(8,3,3,3,device='cuda')); torch.cuda.synchronize(); print('CUDNN_POST_OK', torch.__version__, torch.cuda.get_device_name(0))"

# Gate 1: frozen unit tests
"$PYBIN" -m pytest -q tests/test_consensus.py tests/test_overlay.py tests/test_detectors.py tests/test_triage.py tests/test_arm4_primitives.py

# Verify & unpack external + arm5 tarballs + fetch AmalgaMatch
echo "{EXT_SHA256}  /tmp/arm3_external.tar.gz" | sha256sum -c -
echo "{arm5_sha}  /tmp/arm5_bundle.tar.gz" | sha256sum -c -
mkdir -p /home/ubuntu/data
tar -xzf /tmp/arm3_external.tar.gz -C /home/ubuntu/data
tar -xzf /tmp/arm5_bundle.tar.gz -C /home/ubuntu/data
rm -f /tmp/arm3_external.tar.gz /tmp/arm5_bundle.tar.gz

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

# Gate 2: 1-pair GPU smoke across all 5 backbones
for bb in {bb_list}; do
  echo "=== ARM5 SMOKE GATE: $bb ==="
  "$PYBIN" scripts/run_arm5.py --backbone "$bb" --device cuda --modules {modules} --limit 1 \\
    --arm5-data /home/ubuntu/data/arm5_data \\
    --amalgamatch-root /home/ubuntu/data/AmalgaMatch \\
    --external-root /home/ubuntu/data/arm3_external \\
    --out-dir "/home/ubuntu/arm5-out/smoke/$bb"
  "$PYBIN" - "$bb" <<'PY'
import csv, sys, pathlib
bb = sys.argv[1]
for sub in ("5b_real", "5b_gt", "5c", "5d", "5e"):
    p = pathlib.Path(f"/home/ubuntu/arm5-out/smoke/{{bb}}/arm5_{{bb}}_{{sub}}.csv")
    rows = list(csv.DictReader(p.open(newline="", encoding="utf-8")))
    assert len(rows) >= 1, f"{{bb}} {{sub}}: empty"
    bad = [r for r in rows if r.get("error_kind") == "infrastructure"]
    assert not bad, f"{{bb}} {{sub}} INFRA: {{bad[0]['error']}}"
print(f"ARM5 SMOKE OK {{bb}}")
PY
done
echo "ALL_ARM5_SMOKE_GATES_PASS"

cat > /home/ubuntu/run_arm5_campaign.sh << 'RUNEOF'
#!/bin/bash
set -uo pipefail
PYBIN=$(cat /home/ubuntu/arm5_pybin)
export PATH="$(dirname "$PYBIN"):$PATH"
LD_SAVED=$(cat /home/ubuntu/arm5_ld_library_path 2>/dev/null || true)
if [ -n "$LD_SAVED" ]; then
  export LD_LIBRARY_PATH="$LD_SAVED"
fi
export PYTHONPATH=/home/ubuntu/cma/src
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/home/ubuntu/hf_cache
export TORCH_HOME=/home/ubuntu/torch_cache
cd /home/ubuntu/cma
OUT=/home/ubuntu/arm5-out

for bb in {bb_list}; do
  echo "ARM5_BB_START $bb $(date -Iseconds)"
  "$PYBIN" scripts/run_arm5.py --backbone "$bb" --device cuda --modules {modules} \\
    --arm5-data /home/ubuntu/data/arm5_data \\
    --amalgamatch-root /home/ubuntu/data/AmalgaMatch \\
    --external-root /home/ubuntu/data/arm3_external \\
    --out-dir "$OUT/csv" > "$OUT/$bb.log" 2>&1
  RC=$?
  echo "ARM5_BB_DONE $bb rc=$RC $(date -Iseconds)"
done

tar -czf /home/ubuntu/arm5-out.tar.gz -C /home/ubuntu arm5-out
sha256sum /home/ubuntu/arm5-out.tar.gz > /home/ubuntu/arm5-out.sha256
echo "ARM5_ALL_DONE $(cat /home/ubuntu/arm5-out.sha256)"
for i in $(seq 1 180); do [ -f /home/ubuntu/PULLED ] && exit 0; sleep 30; done
sudo shutdown -h now
RUNEOF
chmod +x /home/ubuntu/run_arm5_campaign.sh
nohup setsid /home/ubuntu/run_arm5_campaign.sh </dev/null >/home/ubuntu/arm5-out/campaign.log 2>&1 &
echo "DETACHED_ARM5_LAUNCH_OK"
"""


def monitor(ip: str, run_dir: pathlib.Path, raw_dir: pathlib.Path) -> bool:
    seen, pulled, fails = 0, set(), 0
    while True:
        for _ in range(6):
            if (run_dir / "STOP").exists():
                log("STOP file detected; exiting monitor (teardown follows)")
                return False
            time.sleep(10)
        try:
            rc, out, err = ssh_quick(ip, "cat /home/ubuntu/arm5-out/campaign.log 2>/dev/null || true")
            if rc != 0:
                raise RuntimeError(err.strip())
            fails = 0
        except Exception as e:
            fails += 1
            log(f"monitor ssh miss #{fails}: {e}")
            if fails >= 15:
                raise RuntimeError("lost SSH for 15 min; hard cap will terminate box")
            continue

        lines = out.splitlines()
        for ln in lines[seen:]:
            log(f"[REMOTE] {ln}")
            if ln.startswith("ARM5_BB_DONE "):
                bb = ln.split()[1]
                if bb not in pulled:
                    for mod in MODULES:
                        scp_pull(ip, f"/home/ubuntu/arm5-out/csv/arm5_{bb}_{mod}.csv", LOCAL_RES / f"arm5_{bb}_{mod}.csv")
                    scp_pull(ip, f"/home/ubuntu/arm5-out/{bb}.log", run_dir / f"{bb}.log")
                    log(f"PULLED backbone={bb}")
                    pulled.add(bb)
        seen = len(lines)

        if any(ln.startswith("ARM5_ALL_DONE") for ln in lines):
            ok_sha = scp_pull(ip, "/home/ubuntu/arm5-out.sha256", raw_dir / "arm5-out.sha256")
            ok_tar = scp_pull(ip, "/home/ubuntu/arm5-out.tar.gz", raw_dir / "arm5-out.tar.gz")
            if ok_sha and ok_tar:
                expected = (raw_dir / "arm5-out.sha256").read_text(encoding="utf-8").split()[0]
                actual = hashlib.sha256((raw_dir / "arm5-out.tar.gz").read_bytes()).hexdigest()
                if expected != actual:
                    raise RuntimeError(f"arm5-out.tar.gz sha256 mismatch: {actual} != {expected}")
                log(f"VERIFIED arm5-out.tar.gz sha256={actual}")
                ssh_quick(ip, "touch /home/ubuntu/PULLED")
                return True
            return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="immi-arm5-v1")
    ap.add_argument("--backbones", default=",".join(BACKBONES))
    ap.add_argument("--modules", default=",".join(MODULES))
    ap.add_argument("--instances", default="g6e.xlarge,g6e.2xlarge")
    ap.add_argument("--cap-usd", type=float, default=5.0)
    args = ap.parse_args()

    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]

    global STATE_FILE
    run_dir = pathlib.Path(rf"D:\correlative-microscopy\arm5_aws\{args.tag}")
    raw_dir = pathlib.Path(r"D:\correlative-microscopy\arm5_raw")
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    STATE_FILE = run_dir / "state.json"

    head = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    campaign = [
        "src/cma/estimators/consensus.py",
        "src/cma/overlay.py",
        "src/cma/detectors.py",
        "scripts/run_arm5.py",
        "scripts/aws_arm5_launch.py",
        "results/arm4/pairs_multivendor.txt",
    ]
    dirty = subprocess.run(["git", "-C", str(WORKTREE), "status", "--porcelain", "--", *campaign], capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"Uncommitted Arm 5 campaign files; commit before launch:\n{dirty}")

    if not EXT_TAR.is_file() or hashlib.sha256(EXT_TAR.read_bytes()).hexdigest() != EXT_SHA256:
        raise SystemExit(f"External pool archive {EXT_TAR} missing or sha256 mismatch")
    if not ARM5_TAR.is_file() or not ARM5_SHA_FILE.is_file():
        raise SystemExit(f"Arm 5 bundle {ARM5_TAR} missing; run scripts/pack_arm5_bundle.py first")
    arm5_sha = ARM5_SHA_FILE.read_text(encoding="utf-8").strip().split()[0]

    bundle = run_dir / "cma.bundle"
    subprocess.run(["git", "-C", str(WORKTREE), "bundle", "create", str(bundle), BRANCH], check=True, capture_output=True)

    ident = aws("sts", "get-caller-identity")
    log(f"AWS_OK {ident['Arn']} frozen={head} backbones={backbones} modules={args.modules} cap=${args.cap_usd:.2f}")
    keep_awake(True)
    my_ip = urllib.request.urlopen("https://checkip.amazonaws.com", timeout=15).read().decode().strip()
    ts = time.strftime("%Y%m%d-%H%M%S")
    name = f"cma-immi-arm5-{ts}"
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
        state["sg_id"] = aws(
            "ec2", "create-security-group", "--group-name", name,
            "--description", "Temp SSH for CMA IMMI Arm 5", "--vpc-id", VPC_ID,
        )["GroupId"]
        aws(
            "ec2", "authorize-security-group-ingress", "--group-id", state["sg_id"],
            "--protocol", "tcp", "--port", "22", "--cidr", f"{my_ip}/32", parse_json=False,
        )
        save(state)

        subnets = aws("ec2", "describe-subnets", "--filters", f"Name=vpc-id,Values={VPC_ID}")["Subnets"]
        subnets.sort(key=lambda s: (0 if s["AvailabilityZone"].endswith("a") else 1, s["AvailabilityZone"]))
        bdm = json.dumps([{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 150, "VolumeType": "gp3", "DeleteOnTermination": True}}])

        instances = [(t.strip(), RATES[t.strip()]) for t in args.instances.split(",") if t.strip()]
        for itype, rate in instances:
            cap_minutes = min(6 * 60, int(math.floor(args.cap_usd / rate * 60)))
            tags = json.dumps([{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": name},
                {"Key": "Owner", "Value": "frank"},
                {"Key": "Purpose", "Value": f"CMA-IMMI-Arm5-{args.tag}"},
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
                    state.update(
                        instance_id=res["Instances"][0]["InstanceId"],
                        instance_type=itype, rate=rate, cap_minutes=cap_minutes, az=sub["AvailabilityZone"],
                    )
                    save(state)
                    log(f"LAUNCHED {state['instance_id']} {itype} {sub['AvailabilityZone']} hard_stop=+{cap_minutes}m")
                    break
                except Exception as e:
                    log(f"TRY {itype} {sub['AvailabilityZone']}: {str(e).splitlines()[-1][:160]}")
            if state.get("instance_id"):
                break
        if not state.get("instance_id"):
            raise RuntimeError("no g6e capacity in us-east-1")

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

        log("Uploading git bundle, external tarball, and Arm 5 bundle...")
        subprocess.run(["scp", *SSH_OPTS, str(bundle), f"ubuntu@{ip}:/tmp/cma.bundle"], check=True)
        subprocess.run(["scp", *SSH_OPTS, str(EXT_TAR), f"ubuntu@{ip}:/tmp/arm3_external.tar.gz"], check=True)
        subprocess.run(["scp", *SSH_OPTS, str(ARM5_TAR), f"ubuntu@{ip}:/tmp/arm5_bundle.tar.gz"], check=True)

        log("Running provisioning + unit tests + 5-matcher GPU smoke gate...")
        ssh_stream(ip, provision_and_launch_script(backbones, args.modules, arm5_sha))
        log("ALL GATES PASSED, detached Arm 5 campaign running; monitoring...")
        ok = monitor(ip, run_dir, raw_dir)
        log(f"ARM5 CAMPAIGN FINISHED ok={ok}")
    finally:
        teardown(state)
        keep_awake(False)


if __name__ == "__main__":
    main()
