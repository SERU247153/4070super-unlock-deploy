# Source Patches (NVIDIA 610.x / Rocky 9 RPM)

이 디렉터리는 [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) **v2.0.0** 위에 적용하는
RTX 4070 SUPER(AD104, `10de:2783`) 실배포용 패치입니다.

## 적용 방법

```bash
git clone https://github.com/Zagitta/gpu-unlock
cd gpu-unlock
# 아래 파일들을 해당 경로에 덮어쓴 뒤 빌드
cp ../source-patches/kernel/gpu_unlock/unlock_610.c kernel/gpu_unlock/unlock_610.c
cp ../source-patches/packaging/rpm/gpu-unlock.spec packaging/rpm/gpu-unlock.spec
make install   # 또는 packaging/rpm 빌드 (Rocky 9)
```

## 변경 사항

| 파일 | 변경 |
|---|---|
| `kernel/gpu_unlock/unlock_610.c` | NVIDIA 드라이버 **610.x** GSP 펌웨어 자산 지원 (4070 SUPER 실배포) |
| `packaging/rpm/gpu-unlock.spec` | **Rocky Linux 9(RHEL 계열)** RPM/DKMS 패키징 |

## 실측 (2026-11-01, 콜드 파워 사이클 후)

- FP16 · FP32 누적 GEMM: 70.3 → 126.9 TFLOPS (**+81%**)
- BF16 · FP32 누적 GEMM: 69.1 → 132.9 TFLOPS (**+92%**)
- FlashAttention 순방향(4096 토큰): 215.3 TFLOPS

> ⚠️ Ada 세대는 Experimental 상태입니다. 언록 시도 전 반드시 **완전 콜드 파워 사이클(30초+)**이 필요하며,
> 실패 시 부트 옵션 제거 후 웜 재부팅으로 복구할 수 있습니다 (상세: docs/troubleshooting.md).
