#!/usr/bin/env bash
# Train the 8x8 enhanced-token-representation WaveDiT, optionally warm-started from a
# PI-resized 8x8 checkpoint.
#
#   bash train_8x8_tokenrep.sh                          # train from scratch
#   bash train_8x8_tokenrep.sh /path/to/pi_resized.pth  # warm-start from a checkpoint
#
# The warm-start checkpoint should be a weights-only PI-resized 8x8 model (the linear
# patch_in/patch_out already at 8x8 shape). It loads non-strict, so the new overlap_conv
# and pixel_shuffle residual branches start at zero and the run begins bit-identical to
# the PI-resized baseline, then learns the intra-patch structure.
set -euo pipefail

# The PATH python3 has no torch on this host; default to the wavedit conda env.
PYTHON="${PYTHON:-/lv_all/miniconda3/envs/wavedit_env/bin/python}"
CONFIG="configs/cfm_8x8_tokenrep.yaml"
WARMSTART="${1:-}"
LOG_DIR="logs"
mkdir -p "${LOG_DIR}"

RUN_CONFIG="${CONFIG}"
if [[ -n "${WARMSTART}" ]]; then
  if [[ ! -f "${WARMSTART}" ]]; then
    echo "Warm-start checkpoint not found: ${WARMSTART}" >&2
    exit 1
  fi
  # Materialise a run config with resume_from pointing at the warm-start checkpoint.
  RUN_CONFIG="${LOG_DIR}/cfm_8x8_tokenrep_warmstart.yaml"
  WARMSTART="${WARMSTART}" "${PYTHON}" - "${CONFIG}" "${RUN_CONFIG}" <<'PY'
import os, sys, yaml
src, dst = sys.argv[1], sys.argv[2]
with open(src) as f:
    cfg = yaml.safe_load(f)
cfg.setdefault("train", {})["resume_from"] = os.environ["WARMSTART"]
cfg["run_name"] = cfg.get("run_name", "WaveDiT_CFM_8x8_TokenRep") + "_warmstart"
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"Wrote warm-start config -> {dst} (resume_from={os.environ['WARMSTART']})")
PY
fi

run_name="$(basename "${RUN_CONFIG%.*}")"
log_file="${LOG_DIR}/train_${run_name}.log"

echo "Launching WaveDiT 8x8 token-rep training | config=${RUN_CONFIG} | gpu=${CUDA_VISIBLE_DEVICES:-all} | log=${log_file}"
PYTHONPATH=. nohup "${PYTHON}" -u scripts/train.py "${RUN_CONFIG}" > "${log_file}" 2>&1 &
echo "Started in background (PID $!). Follow with: tail -f ${log_file}"
