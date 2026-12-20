"""
scripts/monitor_ciciot.py
Checks Kaggle status for the 5 CICIoT2023 kernels, downloads completed outputs,
and automatically triggers merge_ciciot.py when all 5 are complete.
"""

import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "kaggle_deploy" / "logs"
USER = "amirhosseinthefathi"
KERNELS = [
    "run-ciciot-mlp",
    "run-ciciot-lgbm",
    "run-ciciot-xgb",
    "run-ciciot-rf",
    "run-ciciot-smote",
]

def check_status(slug: str) -> str:
    try:
        res = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{slug}"], capture_output=True, text=True, timeout=45)
        out = res.stdout.strip()
        if "KernelWorkerStatus.COMPLETE" in out:
            return "COMPLETE"
        elif "KernelWorkerStatus.RUNNING" in out:
            return "RUNNING"
        elif "KernelWorkerStatus.QUEUED" in out:
            return "QUEUED"
        elif "KernelWorkerStatus.ERROR" in out:
            return "ERROR"
        return "UNKNOWN"
    except subprocess.TimeoutExpired:
        print(f"  [Warning] Status check timed out for {slug}")
        return "TIMEOUT"
    except Exception as e:
        print(f"  [Warning] Error checking status for {slug}: {e}")
        return "ERROR"

def download_output(slug: str) -> bool:
    dest = LOGS_DIR / slug
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading {slug} -> {dest}...")
    try:
        res = subprocess.run(["kaggle", "kernels", "output", f"{USER}/{slug}", "-p", str(dest)], capture_output=True, text=True, timeout=300)
        print(res.stdout)
        if res.stderr:
            print("  Stderr:", res.stderr.strip())
    except subprocess.TimeoutExpired:
        print(f"  [Warning] Download timed out for {slug}")
        return False
    except Exception as e:
        print(f"  [Warning] Error downloading {slug}: {e}")
        return False
    # verify if files exist
    m_files = list(dest.rglob("metrics_long.csv"))
    return len(m_files) > 0

def main():
    print("[Monitor CICIoT] Checking kernel statuses...")
    all_complete = True
    statuses = {}
    for k in KERNELS:
        st = check_status(k)
        statuses[k] = st
        print(f"  {k:<20}: {st}")
        if st != "COMPLETE":
            all_complete = False
        else:
            # Check if downloaded
            dest = LOGS_DIR / k
            m_files = list(dest.rglob("metrics_long.csv")) if dest.exists() else []
            if not m_files:
                ok = download_output(k)
                if ok:
                    print(f"  [+] Successfully downloaded {k}")
                else:
                    print(f"  [-] Output download pending or empty for {k}")
            else:
                print(f"  [+] Already downloaded {k}")

    if all_complete:
        print("\n[Monitor CICIoT] ALL 5 KERNELS ARE COMPLETE! Triggering master merge...")
        from scripts.merge_ciciot import merge_ciciot
        success = merge_ciciot()
        if success:
            print("[Monitor CICIoT] Successfully merged all CICIoT2023 artifacts!")
            sys.exit(0)
        else:
            print("[Monitor CICIoT] Merge failed!")
            sys.exit(1)
    else:
        print("\n[Monitor CICIoT] Some kernels are still running. Waiting for next check.")
        sys.exit(2)

if __name__ == "__main__":
    main()
