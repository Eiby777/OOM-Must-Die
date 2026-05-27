# OOM Must Die

**Inferencia lossless de modelos de difusión en cualquier presupuesto de VRAM.**

Este proyecto existe para responder una pregunta concreta:

> ¿Es posible ejecutar un modelo de difusión completo —sin cuantizar, sin destilar, sin recortar la atención espacial— en una GPU con poca VRAM, manteniendo exactamente la misma matemática que se ejecutaría en una GPU de 24 GB o más?

La respuesta que persigue: **sí**, moviendo pesos y activaciones en lugar de alterar el cómputo.

---

## La apuesta

La mayoría de soluciones low-VRAM para difusión eligen aproximar el modelo (strips, ventanas de atención, cuantización, destilación). Este proyecto toma el camino opuesto.

**Modo exacto (`exact-low-vram`):**
- Matemática idéntica al camino de referencia en la misma máquina y stack
- Sin strips, sin ventanas de atención, sin cambios en el grafo computacional
- Solo se mueven bytes (streaming de pesos + paging de activaciones + chunking de atención que preserva contexto completo)

El camino aproximado basado en strips (`approx-low-vram`) fue un experimento temprano
(anterior al paging de activaciones) que alteraba la matemática del modelo. Fue retirado
completamente (ver Decision D9 en la documentación). El proyecto está 100% enfocado en el
camino exacto.

---

## Qué existe hoy (mayo 2026)

- **SD 1.5 full-frame** a 512×512 y 1024×1024 sin strips en una RTX 3060 Laptop de 6 GB
- Contrato de exactitud validado en misma GPU: MAE 0 entre camino de referencia y camino con paging + chunked attention (gates M5 y M6 con prompts de estrés)
- Streaming de bloques del UNet + paging de conexiones residuales + chunked full-context attention
- Planificador de VRAM (`--max-vram-mb`) que decide chunk size y activación de paging
- CLI con dos modos de memoria claramente separados (`reference`, `exact-low-vram`)
- Infraestructura de verificación rigurosa: gold references, forensic bundles en RTX 4090, probes de paridad por paso, localización de drift

El trabajo de validación cross-GPU (3060 vs 4090) demostró que las diferencias de fp16 y generadores CUDA son comportamiento inherente de máquina y stack, no bugs del motor de memoria. El contrato se ajustó en consecuencia: **lossless en el mismo stack**, no bit-exact entre GPUs distintas (Decision D8).

SDXL es la prioridad actual como última implementación separada por familia. A partir de Flux, el desarrollo ocurrirá directamente sobre el generalizador de memoria.

---

## Principios (no negociables)

- Más tiempo a cambio de menos VRAM está bien. La latencia se optimiza después.
- No se acepta "se ve bien" como prueba. Solo gates numéricos (MAE, max diff, PSNR, hashes por paso).
- No se mezclan múltiples cambios en una misma prueba de paridad.
- No se promete lo que la evidencia contradice (ver Decision D8 en los documentos).
- El código de referencia y el código exacto deben poder compartir el scheduler, el CFG y el resto de la lógica computacional.

---

## Requisitos

- Python 3.12+
- PyTorch 2.12+ con CUDA 13.0 (cu130)
- `uv` para gestión de entorno
- Un checkpoint de Stable Diffusion 1.5 en formato diffusers (estructura de carpetas con `unet/`, `vae/`, `text_encoder/`, etc.)

```bash
export DIVINEIMAGE_SD15_CHECKPOINT=/ruta/al/snapshot/de/stable-diffusion-v1-5
```

---

## Desarrollo

```bash
uv sync
uv run ruff check .
uv run pytest tests/tier1 tests/tier2 -q
```

Ejecución (requiere checkpoint):

```bash
uv run divineimage generate \
  --model sd15 \
  --memory-mode exact-low-vram \
  --width 1024 --height 1024 --steps 4 \
  --prompt "un cubo rojo sobre fondo blanco" \
  --seed 42 \
  --checkpoint "$DIVINEIMAGE_SD15_CHECKPOINT" \
  --reference ./mi_salida
```

El comando de entrada actual es `divineimage`. El nombre definitivo probablemente será `oom` u `oomd`.

---

## Estructura del repositorio

```
src/divineimage/
├── cli.py
├── engine/           # MemoryManager, ActivationPager, streams, tier transport
├── loader/           # mmap safetensors, schedule builder, reordenamiento por bloques
├── models/
│   ├── sd15/         # Implementación nativa madura (CLIP, UNet streaming, VAE)
│   ├── sdxl/         # En desarrollo (última implementación separada)
│   └── ...
├── pipelines/
├── harness/          # Bit-exact asserts, manifests, probes de paridad
└── profiler/

docs/exact_low_vram_pivot/   # Documentación de diseño actual y handoff (lectura obligatoria)
tests/
  tier1/   # Unit + determinismo + CLI
  tier2/   # Gates de paridad en GPU (lo importante)
  tier3/   # Comparación contra artifacts de referencia
```

---

## Documentación técnica

La documentación viva del proyecto está en:

- `docs/exact_low_vram_pivot/` — La fuente de verdad actual (misión, arquitectura, reglas de no-go, estado, trabajo restante, forensic, etc.)
- `PROJECT_OVERVIEW.md` — Visión general en español
- `_bmad-output/planning-artifacts/architecture.md` — Diseño arquitectónico profundo

---

## Nota

Este es un proyecto personal de investigación e ingeniería en sistemas de inferencia. No está pensado para uso en producción ni para consumo externo en este momento.

Su objetivo es resolver un problema difícil con rigor y honestidad técnica, y construir un motor de memoria que pueda servir como base para generaciones posteriores de modelos de difusión (una vez que SDXL, Flux bajo el generalizador y la madurez del sistema lo justifiquen).

La publicación se evaluará cuando el trabajo esté sustancialmente más avanzado.

---

---

**Stack técnico:** Python 3.12 · PyTorch 2.12+cu130 · safetensors · CUDA 13.0

**Nombre oficial:** OOM Must Die  
**Paquete Python (implementación interna):** `divineimage`
