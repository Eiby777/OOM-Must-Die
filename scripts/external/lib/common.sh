#!/usr/bin/env bash
# Shared helpers for external VM scripts.

external_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
external_dir="$(cd "${external_lib_dir}/.." && pwd)"

detect_repo_root() {
  if [[ -n "${DIVINEIMAGE_REPO_ROOT:-}" ]]; then
    echo "$(cd "${DIVINEIMAGE_REPO_ROOT}" && pwd)"
    return 0
  fi
  local candidate="${external_dir}/../.."
  if [[ -f "${candidate}/pyproject.toml" ]]; then
    echo "$(cd "${candidate}" && pwd)"
    return 0
  fi
  echo "error: cannot find DivineImage repo root." >&2
  echo "  Clone the repo on this machine and/or export DIVINEIMAGE_REPO_ROOT=/path/to/Equinox" >&2
  return 1
}

project_venv_path() {
  local repo_root="$1"
  echo "${repo_root}/.venv"
}

venv_python() {
  local repo_root="$1"
  echo "$(project_venv_path "${repo_root}")/bin/python"
}

load_external_env() {
  local env_file="${external_dir}/external.env"
  if [[ -f "${env_file}" ]]; then
    # shellcheck disable=SC1090
    set -a
    source "${env_file}"
    set +a
  fi
}

write_external_env_kv() {
  local key="$1"
  local value="$2"
  local env_file="${external_dir}/external.env"
  touch "${env_file}"
  if grep -q "^${key}=" "${env_file}" 2>/dev/null; then
    sed -i "s|^${key}=.*|${key}=${value}|" "${env_file}"
  else
    echo "${key}=${value}" >> "${env_file}"
  fi
}

ensure_uv_on_path() {
  if command -v uv >/dev/null 2>&1; then
    return 0
  fi
  if [[ -x "${HOME}/.local/bin/uv" ]]; then
    export PATH="${HOME}/.local/bin:${PATH}"
    return 0
  fi
  return 1
}

install_uv_bootstrap() {
  echo "Installing uv (project-local tool, not system Python packages)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
}

# Create <repo>/.venv and install all Python deps inside it (never system-wide pip).
ensure_project_venv() {
  local repo_root="$1"
  local venv_path
  venv_path="$(project_venv_path "${repo_root}")"

  if ensure_uv_on_path; then
    if [[ ! -d "${venv_path}" ]]; then
      echo "Creating isolated venv at ${venv_path}..."
      (cd "${repo_root}" && uv venv "${venv_path}")
    fi
    echo "Installing project dependencies into ${venv_path}..."
    (cd "${repo_root}" && uv sync)
  else
    if [[ ! -x "${venv_path}/bin/python" ]]; then
      echo "Creating isolated venv at ${venv_path}..."
      python3 -m venv "${venv_path}"
    fi
    local pip="${venv_path}/bin/pip"
    echo "Installing project dependencies into ${venv_path} (pip fallback, still isolated)..."
    "${pip}" install --upgrade pip wheel
    "${pip}" install torch --index-url https://download.pytorch.org/whl/cu130
    "${pip}" install \
      "diffusers>=0.37.1" \
      "huggingface-hub>=1.16.1" \
      "pillow>=12.2.0" \
      "python-dotenv>=1.2.2" \
      "safetensors>=0.7.0" \
      "transformers>=5.9.0"
    "${pip}" install -e "${repo_root}" --no-deps
  fi

  if [[ ! -x "${venv_path}/bin/python" ]]; then
    echo "error: failed to create venv at ${venv_path}" >&2
    return 1
  fi
  echo "OK: isolated venv ready at ${venv_path}"
}

require_project_venv() {
  local repo_root="$1"
  local py
  py="$(venv_python "${repo_root}")"
  if [[ ! -x "${py}" ]]; then
    echo "error: venv not found at $(project_venv_path "${repo_root}")" >&2
    echo "  run ./02_download_model.sh first (creates .venv and installs deps)" >&2
    return 1
  fi
}

run_in_venv() {
  local repo_root="$1"
  shift
  require_project_venv "${repo_root}"
  local py
  py="$(venv_python "${repo_root}")"
  (cd "${repo_root}" && "${py}" "$@")
}
