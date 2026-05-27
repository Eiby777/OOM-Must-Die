# OOM Must Die (anteriormente DivineImage / Equinox) — Visión y arquitectura

**Nombre oficial del proyecto:** OOM Must Die

Documento de contexto para revisión externa. Estado a **mayo 2026**.

---

## 1. Idea del proyecto

**OOM Must Die** es un runtime de inferencia CUDA para modelos de difusión (Stable Diffusion 1.5, SDXL, Flux…) pensado para **hardware con poca VRAM** (objetivo: desde ~4 GB, desarrollo en RTX 3060 Laptop 6 GB). El nombre anterior del proyecto fue DivineImage.

La promesa central: **misma calidad que una referencia “ideal”** (sin cuantización, sin destilación, sin degradar el modelo), pero ejecutando con:

- **Streaming de pesos** del UNet bloque a bloque (no cargar el UNet entero en VRAM).
- **Strips** (ventanas verticales solapadas) para acotar la memoria de atención espacial.
- **Determinismo** configurable (modo verify) y contrato **bit-exact** en mismo hardware.
- Evicción de CLIP tras encode para liberar VRAM antes del denoising.

No es un wrapper de diffusers para producción: la intención es **reimplementación nativa** + motor de memoria propio. diffusers/transformers se usan donde aún no hay paridad nativa completa o como referencia en tests.

**Nombre oficial:** OOM Must Die  
**Paquete Python (implementación):** `divineimage`  
**Repositorio (carpeta en disco):** `OOM Must Die` (anteriormente Equinox)

---

## 2. Problema que ataca

En GPUs de 6 GB, un pipeline clásico SD 1.5 (~1.7 GB UNet + atención sobre grid completo + CFG batch=2) **OOM** o pico de VRAM inaceptable.

Dos palancas principales en este codebase:

| Palanca | Qué hace |
|---------|----------|
| **Engine spine (Epic 3B)** | Carga/ejecuta/evicta bloques del UNet secuencialmente; pesos en safetensors derivado reordenado por bloques. |
| **Strips (SW-6…SW-9)** | En cada paso DDIM, el UNet ve solo una **franja vertical** del latent (~64 px de ancho en espacio latent, configurable); las franjas se mezclan con pesos lineales. La coherencia global emerge en varios pasos de denoising. |

---

## 3. Arquitectura en capas

```text
┌─────────────────────────────────────────────────────────────┐
│  CLI (oom generate | divineimage generate — transitorio)    │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────┐
│  Pipelines (TextToImagePipeline, img2img, video…)           │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────┐
│  SD15Native / SDXLNative  — orquestación end-to-end         │
│    CLIP encode → evict → init noise → denoise → VAE decode  │
└─────┬───────────────────────────────────────────────┬───────┘
      │                                               │
      │  modo normal                                  │  use_strips=True
      │  CFG batch=2                                  │  CFG secuencial + strips
      ▼                                               ▼
┌──────────────────┐                    ┌──────────────────────────┐
│ SD15Streaming    │                    │ StrippingDenoiser        │
│ Runner           │◄───────────────────│ (ventanas + blend)       │
│ (block streaming)│                    └──────────────────────────┘
└────────┬─────────┘
         │
┌────────▼──────────────────────────────────────────────────────┐
│  Engine: MemoryManager, StreamOrchestrator, BlockPlan,        │
│  tier transport VRAM↔Pinned↔Disk, CFG fusion, profiler        │
└────────┬──────────────────────────────────────────────────────┘
         │
┌────────▼──────────────────────────────────────────────────────┐
│  Loader: mmap safetensors, derived checkpoint, schedule       │
└───────────────────────────────────────────────────────────────┘
```

### 3.1 Componentes nativos SD 1.5 (estado actual)

| Componente | Implementación | Notas |
|------------|----------------|-------|
| **CLIP text encoder** | Nativo (`sd15/clip.py`) | Atención **causal**; pesos desde safetensors. Tokenizer: transformers. |
| **UNet** | Nativo + streaming (`sd15/streaming.py`, bloques en `unet_blocks.py`) | Fix reciente: embeddings sinusoidales de timestep alineados con diffusers. |
| **VAE decode** | Nativo (`sd15/vae.py`) | Incluye `post_quant_conv` antes del decoder. |
| **Scheduler DDIM** | **Dual** | Modo normal: `diffusers.DDIMScheduler.from_pretrained`. Modo strips: `NativeDDIMScheduler`. |
| **Strips** | `models/stripping.py` + `models/window.py` | Auto-tuning con `--max-vram-mb` (window, overlap, batch de strips). |

### 3.2 Checkpoint esperado

Variable de entorno: `DIVINEIMAGE_SD15_CHECKPOINT`

Debe ser un **directorio layout diffusers/HuggingFace**, p. ej. snapshot de `runwayml/stable-diffusion-v1-5`:

```text
checkpoint/
  text_encoder/*.safetensors
  unet/*.safetensors          → genera *.derived.safetensors
  vae/*.safetensors
  tokenizer/
  scheduler/
```

**Limitación:** un solo `.safetensors` por subcarpeta. **No** soporta shards múltiples + `index.json` (común en SDXL/Flux grandes). **No** soporta un único `.safetensors` monolítico tipo CivitAI sin carpetas.

---

## 4. Flujo de inferencia SD 1.5

### Modo normal (`use_strips=False`)

1. Cargar CLIP → tokenizar prompt → embeddings cond/uncond.
2. Evict CLIP a CPU.
3. Inicializar latent ruidoso (512×512 → 64×64×4 en f16).
4. Por cada timestep DDIM:
   - UNet streaming con **CFG batch=2** (cond+uncond en un forward).
5. VAE decode nativo → imagen RGB [0,1].

### Modo bajo VRAM (`use_strips=True`)

1. Igual hasta latent.
2. Por cada timestep:
   - Por cada strip vertical (o batch de strips si hay presupuesto VRAM):
     - Crop ventana del latent.
     - UNet streaming con **CFG secuencial** (uncond forward, luego cond).
     - Blend predicción de ruido en buffer global.
   - Paso scheduler nativo sobre latent completo.
3. VAE decode.

CLI:

```bash
divineimage generate --model sd15 --mode prod \
  --prompt "..." --seed 42 --reference ./out \
  --checkpoint "$DIVINEIMAGE_SD15_CHECKPOINT" \
  --strips                    # window default 64
  --max-vram-mb 4000          # auto window/overlap/batch (implica strips)
```

---

## 5. Gates de calidad (tests tier2)

| Gate | Qué valida | Estado (may 2026) |
|------|------------|-------------------|
| **A1** | CLIP nativo vs HuggingFace | ✅ |
| **A2** | VAE nativo vs diffusers | ✅ |
| **A3** | UNet streaming vs monolito | ✅ |
| **A3b** | UNet nativo vs diffusers | ✅ |
| **A4** | Pipeline E2E imagen vs diffusers (MAE < 0.05) | ✅ |
| **E / SW-9** | Strips vs normal (MAE latente < 0.05, window=64) | ✅ |

Tests GPU: `DIVINEIMAGE_SD15_CHECKPOINT` apuntando al snapshot HF.

---

## 6. Benchmarks empíricos (RTX 3060 Laptop, SD 1.5, 4 pasos DDIM)

Mismo prompt/seed; calidad limitada por pocos pasos (smoke, no producción artística).

| Config | Tiempo | Pico VRAM |
|--------|--------|-----------|
| 512² normal | ~70 s | ~2616 MB |
| 512² strips (default w=64) | ~214 s | ~2097 MB |
| 512² strips `--max-vram-mb 4000` | ~117 s | ~2616 MB (batch=2 strips) |
| 1024² strips `--max-vram-mb 2560` | ~773 s (~13 min) | ~2628 MB (w=40, 7 strips/paso) |
| 1024² strips `--max-vram-mb 4000` | OOM | — |

Relación típica strips default vs normal a 512²: **~3× más lento**, **~20 % menos pico VRAM**. Con presupuesto alto a 512² el beneficio es **batching de strips**, no ventana más ancha (el latent solo tiene 64 columnas).

---

## 7. Estructura del repo (alto nivel)

```text
src/divineimage/
  cli.py                 # CLI principal
  engine/                # Motor memoria, streams CUDA, runner
  loader/                # safetensors mmap, derived checkpoint, schedule
  models/
    sd15/                # CLIP, UNet, VAE, streaming, native orchestrator
    sdxl/                # Paridad SDXL (parcial)
    stripping.py         # StrippingDenoiser genérico
    window.py            # crop, blend, compute_window_size, VRAM budget
  pipelines/             # TextToImagePipeline, stub para tests
  harness/               # Bit-exact, manifests, reference runs
  profiler/              # Timings, overlap, bandwidth
tests/
  tier1/                 # Unit, determinismo, CLI parser
  tier2/                 # GPU parity, strips, e2e
  tier3/                 # Cross-reference vs artifacts
scripts/                 # gen_comparison_images.py, benchmarks strips
```

Documentación de diseño más extensa: `_bmad-output/planning-artifacts/architecture.md`, `streaming-sliding-window-unet.md`.

---

## 8. Determinismo y modos

- **`--mode=verify`**: instrumentación, dumps, bit-exact assert.
- **`--mode=prod`**: inferencia nativa sin stub; latencia real.

Flags globales (`config/determinism.py`): cuDNN deterministic, TF32 off, attention MATH backend (no FlashAttention).

---

## 9. Deuda / límites conocidos

- Scheduler diffusers en modo normal (no 100 % nativo en scheduler).
- Sin soporte checkpoints **multi-shard** por componente.
- SDXL/Flux: nativos parciales; strips genérico existe pero SD 1.5 es el camino más maduro.
- Modelo de VRAM para `--max-vram-mb` es **conservador/heurístico**; a 1024² presupuestos altos pueden OOM en 6 GB reales.
- Strips más lento que normal; tradeoff VRAM ↔ tiempo.
- Epic engine completo (paging activations, disk tier, triple buffer overlap) diseñado en architecture.md; strips fue la vía práctica para desbloquear 6 GB antes de paging completo.

---

## 10. Cómo arrancar (desarrollo)

```bash
uv sync
export DIVINEIMAGE_SD15_CHECKPOINT=/path/to/stable-diffusion-v1-5/snapshot

# Parity gates
uv run pytest tests/tier2/test_sd15_clip_parity.py -q
uv run pytest tests/tier2/test_sd15_e2e_diffusers.py -q

# Comparación visual normal vs strips
uv run python scripts/gen_comparison_images.py
# → ~/.hermes/image_cache/strips_normal.png, strips_w64.png

# Generación CLI
uv run divineimage generate --model sd15 --mode prod \  # CLI transitorio; futuro: `oom` o `oomd`
  --prompt "a red cube" --seed 42 --reference ./out \
  --checkpoint "$DIVINEIMAGE_SD15_CHECKPOINT" --strips --max-vram-mb 4000
```

---

## 11. Preguntas útiles para una revisión externa

1. ¿El argumento de coherencia global vía strips + denoising iterativo es sólido vs atención global por paso?
2. ¿El modelo lineal de `compute_window_size` / `compute_strip_batch` es suficiente o debería calibrarse por GPU?
3. ¿Conviene unificar scheduler nativo en ambos modos y eliminar dependencia diffusers en prod?
4. ¿Prioridad: multi-shard loader vs paging de activaciones vs SDXL strips?
5. ¿Los gates A1–A4 + MAE strips son barra suficiente para “no degradación” o falta cross-GPU perceptual?

---

*Autor del experimento: Eiby. Proyecto personal, no orientado a OSS masivo.*
