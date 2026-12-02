<p align="center">
  <img src="assets/banner_hero.png" alt="RTX 4070 SUPER — GPU UNLOCK" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/OS-Rocky%20Linux%209-10B981?logo=rockylinux&logoColor=white" alt="Rocky Linux 9">
  <img src="https://img.shields.io/badge/GPU-RTX%204070%20SUPER-76B900?logo=nvidia&logoColor=white" alt="RTX 4070 SUPER">
  <img src="https://img.shields.io/badge/Runtime-Docker-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/Workload-PyTorch%20%7C%20Jupyter-EE4C2C" alt="PyTorch">
  <img src="https://img.shields.io/badge/status-ready--to--deploy-22c55e" alt="status">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/BF16-+92%25%20%E2%86%97-22c55e?style=for-the-badge" alt="+92% BF16">
  <img src="https://img.shields.io/badge/FP16-+81%25%20%E2%86%97-22c55e?style=for-the-badge" alt="+81% FP16">
  <img src="https://img.shields.io/badge/FlashAttention-215.3%20TFLOPS-8B5CF6?style=for-the-badge" alt="215.3 TFLOPS">
</p>

<p align="center">
  <b>NVIDIA가 반속으로 잠가둔 4070 SUPER 텐서코어를 소프트웨어로 해제하는 배포 키트</b><br>
  <a href="https://github.com/Zagitta/gpu-unlock">Zagitta/gpu-unlock</a> 기반 · Rocky Linux 9 · 도커 컨테이너 전체 자동 적용
</p>

---

## 🚀 무엇을 하는 키트인가요?

NVIDIA는 GeForce 카드의 **FP16 / BF16 / TF32 텐서 연산을 의도적으로 반속**으로 잠가 둡니다.
이 키트는 [gpu-unlock](https://github.com/Zagitta/gpu-unlock) 을 주피터 노트북 서버(Rocky 9)에 안전하게 적용합니다.

> **핵심 포인트** — 언록은 GPU 칩 레지스터 단위로 걸리므로, 호스트는 물론 **모든 도커 컨테이너의 PyTorch 워크로드에 자동 적용**됩니다.
> GPU 하드웨어에는 아무 흔적이 남지 않으며, 롤백 스크립트로 언제든 원복 가능합니다.

| 워크로드 | 기대 효과 |
|---|---|
| ⚡ FP16/BF16 GEMM (FP32 누적) | **~2배** (실측: 69.1 → 132.9 TFLOPS) |
| 🧠 LLM 프리필 / 프롬프트 처리 | +25~55% |
| 🖼️ 이미지 생성 (FP16/BF16) | +30~55% |
| 🪙 양자화 모델 (INT8/INT4/GGUF) | 거의 없음 |
| 🎮 게임 · FP32 CUDA | 변화 없음 |

## 📈 실측 성능 (2026-11-01, RTX 4070 SUPER)

**언록 전/후 GEMM 처리량** (8192³, FP32 누적, 클럭 2505 MHz 고정) — BF16 69.1 → 132.9 TFLOPS (+92%):

<table>
<tr>
<td align="center"><img src="assets/chart_unlock.png" width="400"/><br/><b>전·후 비교</b></td>
<td align="center"><img src="assets/chart_power_sweep.png" width="400"/><br/><b>전력 스윕</b> (180W 스위트 스팟)</td>
</tr>
<tr>
<td align="center"><img src="assets/chart_clock_sweep.png" width="400"/><br/><b>클럭 스윕</b> (효율 93~97%)</td>
<td align="center"><img src="assets/chart_attention.png" width="400"/><br/><b>FlashAttention</b> (잠김 상한 ≈71 TFLOPS 상회)</td>
</tr>
</table>

원본 데이터는 `results/*.json`에 있으며, `python3 scripts/make_charts.py`로 그래프를 재생성할 수 있습니다.

## 📦 저장소 구조

```
.
├── config.sh                  # ⚙️ 설정 파일 (이것만 수정)
├── README.md
└── scripts/
    ├── 01_preflight.sh        # 사전 점검 (+ --fix 로 패키지 자동 설치)
    ├── 02_install_unlock.sh   # 빌드·설치 + 부트 옵션 등록 (RHEL 호환 패치 내장)
    ├── 03_tune.sh             # 전력 상향·클럭 고정·드라이버 옵션
    ├── 04_benchmark.sh        # FP16/BF16 처리량 전/후 측정 + 캘리브레이션 (도커)
    ├── bench.py               # GEMM 벤치마크 코드 (이론 피크·참조 경로 포함)
    ├── 05_verify.sh           # 언록 적용 확인 (nvidia-smi 통신까지)
    ├── 06_rollback.sh         # 원상복구
    ├── 07_attention_bench.sh  # FlashAttention 실워크로드 성능 측정
    ├── bench_attention.py     # 어텐션 벤치마크 코드
    ├── 08_install_watchdog.sh # 언록 실패 자동 복구 워치독 설치
    ├── 09_safe_reboot.sh      # 유지보수용 안전 웜 재부팅
    ├── 10_calibrate.sh        # 전력·클럭 스윕 캘리브레이션
    └── make_charts.py         # 실측 데이터 그래프 생성
```

## 🔁 배포 흐름

```mermaid
flowchart LR
  A["01<br/>사전 점검"] --> B["04<br/>벤치 (before)"]
  B --> C["02<br/>언록 설치"]
  C --> D["03<br/>튜닝"]
  D --> E(["⭐ 재부팅"])
  E --> F["05<br/>검증"]
  F --> G["04<br/>벤치 (after)"]
  G --> H["🎉 완료"]
```

## 🛠️ 사전 조건

| 항목 | 상태 |
|---|---|
| NVIDIA 드라이버 + `nvidia-smi` | 주피터 서버라면 이미 설치돼 있음 |
| Docker + nvidia-container-toolkit | 벤치마크용 (`--gpus all`) |
| Secure Boot | 🔴 **꺼져 있어야 함** (BIOS) |
| 네트워크 | `github.com` · `download.nvidia.com` 접근 가능 |
| 콘솔 접근 | 첫 재부팅 시 원격 콘솔(IPMI 등) 접근 가능 권장 |

## 🚀 빠른 시작

```bash
# 서버에서 (공개 저장소)
git clone https://github.com/SERU247153/4070super-unlock-deploy.git /opt/gpu-unlock-deploy
cd /opt/gpu-unlock-deploy
```

| # | 명령 | 시점 |
|---|---|---|
| 1️⃣ | `sudo bash scripts/01_preflight.sh --fix` | 콜드 부팅 전 |
| 2️⃣ | `sudo bash scripts/04_benchmark.sh before` | 콜드 부팅 전 |
| 3️⃣ | `sudo bash scripts/02_install_unlock.sh` | 콜드 부팅 전 |
| 4️⃣ | `sudo bash scripts/03_tune.sh` | 콜드 부팅 전 |
| 5️⃣ | **전원 완전 차단 30초+ → 재가동** (콜드 부팅) | ⭐ **언록 적용** |
| 6️⃣ | `sudo bash scripts/05_verify.sh` | 부팅 후 |
| 7️⃣ | `sudo bash scripts/04_benchmark.sh after` | 부팅 후 |

> ⚠️ 5️⃣에서 `sudo reboot`(웜 재부팅)을 쓰면 안 됩니다. 언록은 **완전 콜드 상태**에서만
> 성공하며, 웜 재부팅으로 시도하면 `-110` 실패로 GPU가 멈출 수 있습니다.
> (전원을 끊지 못하는 원격 환경이라면 [트러블슈팅 4절](docs/troubleshooting.md) 참고)

## ⚙️ 설정 (`config.sh`)

| 변수 | 기본값 | 설명 |
|---|---|---|
| `GPU_UNLOCK_TARGETS` | `all` | `all` 또는 특정 카드 (`0000:01:00.0`) |
| `POWER_LIMIT_MODE` | `max` | VBIOS 허용 최대 전력 상향 / 특정 W 값 |
| `CLOCK_LOCK` | `off` | `"2100,2730"` 형식으로 클럭 범위 고정 |
| `ENABLE_STREAM_MEM_OPS` | `1` | `NVreg_EnableStreamMemOPs=1` 등록 |
| `BENCH_MATRIX_SIZE` | `8192` | VRAM 부족 시 `6144` 로 낮춤 |
| `BENCH_CONTAINER` | `jupyter_ai` | `""`=새 컨테이너 실행 / 기존 컨테이너 재사용 |
| `BENCH_LOCK_CLOCKS` | `2505,2505` | 벤치마크 중 클럭 고정 — 전/후 조건 통일용 (카드 부스트 범위 내에서 지정) |
| `BENCH_POWER_SAMPLE` | `1` | 실행 중 전력 샘플링 (평균/최대 기록) |

## 🔬 캘리브레이션 (IEEE TPDS 방법론)

벤치마크는 단순 전·후 비교가 아니라 **3중 교정**으로 검증합니다 (상세: [기술 보고서 4.3절](docs/technical-report.md)):

1. **이론 피크 모델** — 실측 SM 클럭으로 이론 처리량을 계산해 효율(%) 산출 (Sun et al., IEEE TPDS 2023 [7] 상수 기반)
2. **참조 경로** — FP32(CUDA 코어) GEMM은 언록과 무관하게 동일 속도 → 전/후 실행 조건이 동등한지(±10%) 판정
3. **조건 통제** — 클럭 고정(`BENCH_LOCK_CLOCKS`) + 전력 샘플링

판정: 제한 경로 **~2배** + 참조 경로 **안정** → ✅ 언록 성공 (측정 유효)

## ⚖️ 면책 조항 (Disclaimer)

본 저장소의 모든 코드·문서·측정 데이터는 **교육 및 실험 목적**으로 제공됩니다.

- gpu-unlock은 NVIDIA가 의도적으로 걸어둔 성능 제한을 우회하는 방법으로, **GPU 보증 상실, 드라이버/시스템 불안정, 워크로드 장애**의 위험이 수반됩니다.
- 본 저장소의 내용을 사용하여 발생하는 **모든 결과** — 하드웨어 손상, 데이터 손실, 서비스 중단, 보증 상실, 상업적 손해 등을 포함하되 이에 국한되지 않음 — 에 대해 **작성자는 어떠한 책임도 지지 않습니다.**
- 적용 전 반드시 비프로덕션 환경에서 검증하시고, 실제 적용 여부와 그 결과는 전적으로 **사용자 본인의 책임과 판단**에 따릅니다.

## ⚠️ 주의사항

- 🔴 **언록 적용 전 반드시 완전 파워 사이클(전원 차단 30초+) 후 부팅** — 웜 재부팅만으로 시도하면 `-110` 실패로 GPU가 멈출 수 있음 (실전 확인, [트러블슈팅](docs/troubleshooting.md) 2-A). 실패 시 복구법은 부트 옵션 제거 → 재부팅.
- **첫 재부팅**은 반드시 콘솔 접근 가능한 상태에서 — 원격 서버는 보수적으로 진행
- **Secure Boot** ON 상태면 미서명 DKMS 모듈이 조용히 무시됨 (01 스크립트가 걸러냄)
- 전원 차단/재부팅 시 언록은 리셋되지만 **부팅 때 자동 재적용**
- 최대절전(hibernation)은 미지원 (서버라면 무관)
- NVIDIA 드라이버 업데이트에도 언록 유지 · 커널 업데이트 시 DKMS 자동 재빌드
- Rocky 9는 `dkms` 가 **EPEL** 저장소에 있음 (01 스크립트가 자동 설치)

## ↩️ 롤백

```bash
sudo bash scripts/06_rollback.sh   # 확인 질문에 yes
sudo reboot
```

부트 옵션 제거 → 패키지 제거 → 전력/클럭 기본값 복원 → 드라이버 옵션 제거까지 한 번에 수행합니다.

## 🔗 참고

- 📄 [기술 보고서 (논문 스타일)](docs/technical-report.md) — 설계·구현·실험 방법론 + 실측 데이터
- 🛠️ [트러블슈팅 가이드](docs/troubleshooting.md) — 실전 실패 3종과 검증된 복구 절차
- 📓 [실전 배포 일지](docs/deployment-log.md) — 대상 서버 배포 기록
- [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) — 원본 프로젝트 (⭐ 13.9k)
- RTX 40 세대(Ada)는 **Experimental** 단계 — 본 키트의 04/05 스크립트로 적용 여부를 즉시 확인 가능

---

## 🧪 2단계: 서버 최적화 · 실습 환경 · LLM 서빙

언록을 마친 서버에 **실습 스택 · 호스트 튜닝 · 모니터링 · LLM 서빙**을 올립니다. 설정은 `config.phase2.sh` 한 파일이고, **재부팅을 하지 않습니다**.
자세한 내용(1~38번 항목별 위치, 설계 이유)은 [2단계 가이드](docs/phase2-guide.md)를 참고하세요.

| # | 명령 | 내용 |
|---|---|---|
| 1️⃣ | `sudo bash scripts/11_snapshot.sh` | 사전 점검 (읽기 전용) |
| 2️⃣ | `sudo bash scripts/12_container_libs.sh` | 실습 라이브러리 · TF32 자동 주입 · `vLLM (venv)` 커널 · Nsight · nvdashboard · 템플릿 노트북 |
| 3️⃣ | `sudo bash scripts/13_commit_recreate.sh` | 이미지 커밋 + HF 캐시 볼륨 (기존 컨테이너는 백업 보관) |
| 4️⃣ | `sudo bash scripts/14_host_tune.sh` | 부팅 시 전력 캡 180W · Ollama FlashAttention/KV 캐시 q8_0 · taskset |
| 5️⃣ | `sudo bash scripts/16_monitoring.sh up` | DCGM/nvidia_gpu_exporter + Prometheus + Grafana (:3001) |
| 6️⃣ | `sudo bash scripts/17_serve.sh vllm` | OpenAI 호환 서빙 (`vllm-spec` · `vllm-fi` · `vllm-gptq` · `vllm-big` · `sglang` · `trtllm`) |
| 7️⃣ | `sudo bash scripts/18_serve_bench.sh --all` | 모드별 TTFT · TPOT · 처리량 · JSON 유효율 비교 |
| ➕ | `sudo bash scripts/15_mps.sh on` | 다인원 실습용 MPS |
| ➕ | `sudo bash scripts/19_trtllm.sh check\|build\|serve` | TensorRT-LLM (선택, 실험적) |
| ↩️ | `sudo bash scripts/20_phase2_rollback.sh` | 2단계 원복 (1단계 언록은 유지) |

**템플릿 노트북** (`notebooks/`, 주피터의 `gpu-lab-templates/` 에 자동 배포)
- `01_train_optimization` — TF32 · BF16/FP16+GradScaler · FlashAttention · FP8 · fused/8-bit Adam · 체크포인팅 · torch.compile · 누적 · DataLoader/DALI/CUDA 스트림 · 할당자 · datasets 캐시 · Nsight
- `02_qlora_finetune` — QLoRA/DoRA (7B~14B) · Paged 8-bit AdamW · TRL · ZeRO-Offload
- `03_inference_serving` — vLLM API · 동시 요청 · Speculative Decoding/FlashInfer/AWQ·GPTQ 비교 · 구조화 출력 · 도구 호출 · Torch-TensorRT · ONNX Runtime TRT EP
