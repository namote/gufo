# R2-3 브리프: abliteration projection 커널 합치기 (ON 비용 줄이기)

## 문제

- abliteration이 켜진 요청은 느리다.
  - 측정: 운영 c03에서 같은 질문 256토큰, 4회씩 돌렸을 때 OFF 42.3 tok/s, ON(거절 프로파일 writer a2 m05) 38.7 tok/s로 **−8.5%**였다(`plan/research/IDEAS.md` R2 근거).
  - 원인 가설: 패스마다 최대 96곳에서 projection 커널이 따로 돈다. 층마다 attention writer, MLP writer, residual 지점이 있다.
- 동적 abliteration(R2-2, `docs/SERVER.md`의 "Dynamic abliteration" 절)이 들어가서, 감지된 정치 질문은 이 ON 경로로 답한다.
  - 정치 프로파일 `pol-avg`는 residual 세기만 쓴다(48층 모두 1.0, attention과 mlp는 0).
  - 학습한 설정(best3, `build/b1/ablit-pol-20261111/spsa/best3.json`)은 세 종류를 모두 쓴다.

## 목표

- ON 디코드 비용을 OFF 대비 1~2% 수준으로 줄인다.
  - projection(`y − s·d·(dᵀy)`, k방향이면 직교 기저로)을 이미 도는 커널 안에 합친다.
  - 합칠 곳: 잔차 Combine(HC mixer) 커널, writer(attention/MLP 출력) 경로.
- 세기가 0인 지점은 계산하지 않는다. 지금도 그런지 확인한다.
- 결과값은 지금 ON과 수치 오차 안에서 같아야 한다(`speed-over-bit-exactness`).
  - 기존 CPU/GPU 연산 테스트(`qwen38_flash_next.abliteration_ops` 등)로 기준을 확인한다.
  - 필요하면 FP64 기준 테스트를 늘린다.
- OFF 경로는 바뀌면 안 된다. 그래프 키, 커널 선택, 성능 모두 그대로다.
- 동적 감지의 점수 계산 위치(collector와 같은 지점)는 바뀌면 안 된다.

## 참고할 코드

- `src/models/qwen38_flash_next/kernels/rocm/abliteration.hip.cpp`
- `runtime/executor_forward.cpp`(`AbliterationAt`, `ResidualAbliteration`, `AbliterateResidualBatchRows`), `executor_batch.cpp`, `executor_score.cpp`
- HC mixer와 Combine 커널
- `.agents/skills/optimize-kernel/SKILL.md`를 따른다.
- `docs/GFX1151-KNOWHOW.md`를 먼저 읽는다. 이미 측정된 것은 다시 재지 않는다.

## 작업 방식

- 구현 → 다른 리뷰어 검토(메인 세션이 띄운다) → 수정 → 재검토 순서다.
- **GPU 실행은 하지 않는다.** 빌드와 CPU 단위 테스트만 한다.
  - GPU 연산 테스트와 속도 측정은 마지막 통합 패스에서 메인 세션이 한다.
  - 그때 돌릴 테스트 목록과 명령을 보고에 적는다.
- 빌드: `tools/docker/build.sh --build-dir build/int-20261111 gufo`.
- CPU 테스트: `build/b1/build.sh <target>`, `build/b1/build.sh --run /build/obj/<test>`.
- C++ 커밋 전 format 검사: `tools/ci/check-format.py`. pinned clang-format 경로는 `build/abliteration/cpu.sh`를 참고한다.
- 하지 말 것:
  - 운영 서버(`llm`, 포트 18740)와 `~/.local/share/gufo/`를 건드리지 않는다.
  - `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`를 건드리지 않는다.
  - 푸시하지 않는다.
  - `pgrep -f`/`pkill -f`를 쓰지 않는다.
- 커밋은 Conventional Commits 한 줄로 쓰고, 끝에 다음 trailer를 붙인다.

```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016Kh8svoeuCWVkepKUHx2XF
```

- 끝나면 다음을 보고한다.
  - 커밋 목록
  - 합친 지점과 설계 이유
  - 예상 비용 변화(패스당 커널 수, 추가 메모리 트래픽)
  - GPU 통합 패스에서 돌릴 정확성 테스트와 속도 측정 항목
