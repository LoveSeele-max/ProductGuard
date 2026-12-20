"""Own the GPU lock outside the web server, so closing a tab cannot skip recovery."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
CONTAINER = "qwen3.8-27b-fp8-vllm"
BASE = "http://127.0.0.1:8000/"


def read(endpoint):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(BASE + endpoint, timeout=4) as r:
        return r.read().decode()


def idle(metrics):
    for key in ("running", "waiting"):
        counts = [float(line.split()[1]) for line in metrics.splitlines()
                  if line.startswith("vllm:num_requests_"+key+"{")]
        if not counts or any(n != 0 for n in counts):
            return False
    return True


def docker(*args):
    return subprocess.check_output(["sudo", "-n", "docker", *args], text=True, timeout=100).strip()


def enough_memory():
    free = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                    "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                   text=True, timeout=10)
    return int(free.strip()) >= 43*1024


def run_job(folder, status):
    job = [os.environ["PG_PYTHON"], str(HERE/"worker.py"), str(folder)]
    container_id = os.environ.get("PG_IDLE_CONTAINER_ID")
    if not enough_memory() and not container_id:
        status("failed", "显存不足，未启用空闲服务切换。")
        return
    status("verify", "正在校验本地模型")
    subprocess.run(job, env=dict(os.environ, PG_VERIFY_ONLY="1"), check=True, timeout=240)
    restore = False
    try:
        if not enough_memory():
            if not container_id or docker("inspect", "-f", "{{.Id}} {{.State.Running}}", CONTAINER) != container_id+" true":
                status("failed", "显存不足，容器状态不匹配，未停用任何服务。")
                return
            read("health")
            if not idle(read("metrics")):
                status("failed", "vLLM 正在处理请求，请稍后再试。")
                return
            status("release", "正在临时释放空闲 vLLM 的显存")
            restore = True
            docker("stop", "-t", "70", container_id)
        if not enough_memory():
            status("failed", "显存仍不足，本次未生成。")
            return
        status("render", "正在加载 Qwen 并完成 40 步编辑")
        subprocess.run(job, check=True, timeout=480)
        status("ready", "已生成")
    finally:
        if restore:
            docker("start", container_id)
            for _ in range(90):
                try:
                    read("health")
                    (folder/"restored").touch()
                except OSError:
                    time.sleep(3)
                    continue
                else:
                    break
            else:
                raise RuntimeError("vLLM health timeout")


def main(folder):
    def status(state, message):
        tmp = folder / "status.tmp"
        tmp.write_text(json.dumps(dict(state=state, message=message), ensure_ascii=False))
        tmp.replace(folder/"status.json")

    with (folder.parent/"gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            status("failed", "已有任务运行或 vLLM 正在恢复，请稍后再试。")
            return
        try:
            run_job(folder, status)
        except Exception:
            status("failed", "任务或服务恢复异常，请检查服务器任务日志。")
            raise


if __name__ == "__main__":
    main(Path(sys.argv[1]))
