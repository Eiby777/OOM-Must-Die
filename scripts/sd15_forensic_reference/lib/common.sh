#!/usr/bin/env bash
set -euo pipefail

forensic_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
forensic_dir="$(cd "${forensic_lib_dir}/.." && pwd)"

detect_repo_root() {
  if [[ -n "${DIVINEIMAGE_REPO_ROOT:-}" ]]; then
    echo "$(cd "${DIVINEIMAGE_REPO_ROOT}" && pwd)"
    return 0
  fi
  local candidate="${forensic_dir}/../.."
  if [[ -f "${candidate}/pyproject.toml" ]]; then
    echo "$(cd "${candidate}" && pwd)"
    return 0
  fi
  echo "error: cannot find OOM Must Die repo root." >&2
  return 1
}

project_venv_path() {
  echo "$1/.venv"
}

venv_python() {
  echo "$(project_venv_path "$1")/bin/python"
}

ensure_uv_on_path() {
  command -v uv >/dev/null 2>&1 && return 0
  [[ -x "${HOME}/.local/bin/uv" ]] && export PATH="${HOME}/.local/bin:${PATH}" && return 0
  return 1
}

install_uv_bootstrap() {
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
}

ensure_project_venv() {
  local repo_root="$1"
  local venv_path
  venv_path="$(project_venv_path "${repo_root}")"
  if ensure_uv_on_path; then
    [[ -d "${venv_path}" ]] || (cd "${repo_root}" && uv venv "${venv_path}")
    (cd "${repo_root}" && uv sync)
  else
    [[ -x "${venv_path}/bin/python" ]] || python3 -m venv "${venv_path}"
    local pip="${venv_path}/bin/pip"
    "${pip}" install --upgrade pip wheel
    "${pip}" install torch --index-url https://download.pytorch.org/whl/cu130
    "${pip}" install diffusers huggingface-hub pillow python-dotenv safetensors transformers
    "${pip}" install -e "${repo_root}" --no-deps
  fi
}

require_project_venv() {
  local repo_root="$1"
  [[ -x "$(venv_python "${repo_root}")" ]] || {
    echo "error: venv missing - run ./02_download_model.sh" >&2
    return 1
  }
}

run_in_venv() {
  local repo_root="$1"
  shift
  require_project_venv "${repo_root}"
  (cd "${repo_root}" && "$(venv_python "${repo_root}")" "$@")
}

load_forensic_env() {
  local env_file="${forensic_dir}/forensic.env"
  if [[ -f "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
  fi
}

write_forensic_env_kv() {
  local key="$1"
  local value="$2"
  local env_file="${forensic_dir}/forensic.env"
  touch "${env_file}"
  if grep -q "^${key}=" "${env_file}" 2>/dev/null; then
    sed -i "s|^${key}=.*|${key}=${value}|" "${env_file}"
  else
    echo "${key}=${value}" >> "${env_file}"
  fi
}

timestamp_utc() {
  date -u +"%Y%m%d_%H%M%S"
}

default_output_dir() {
  local repo_root="$1"
  echo "${repo_root}/output/sd15_forensic_reference_$(timestamp_utc)"
}
