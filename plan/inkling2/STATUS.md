# Inkling 2 Mini 진행 상태

관리자(메인 세션)가 갱신한다. 단계 정의는 [PLAN.md](PLAN.md).

| 단계 | 상태 | 지시서 | 메모 |
| --- | --- | --- | --- |
| I0 계산식·정답 도구 | 검토 통과, 긴 정답(1.5k/9k) 추가 중 | [I0-I1-BRIEF.md](I0-I1-BRIEF.md) | I1과 한 작업자 |
| I1 변환기 | 검토 통과 (공식 값과 전부 일치, unsloth Q8_K_XL과 텐서 744개 동일) | 위와 같음 | |
| I2 확장 연결층 | 완료 (629594df), 검토 2회 통과 | [I2-I3-BRIEF.md](I2-I3-BRIEF.md) | [I2-DESIGN.md](I2-DESIGN.md). 검토: P1 snapshot/fork 미선언, P2 기본 문맥 1M→32 GiB/세션, P2 기본 샘플링 탐욕 |
| I3 엔진 이식 | 완료 (629594df) | 위와 같음 | BF16은 일반 커널(정확, 속도 미측정). DSpark는 우리 GGUF에서 아직 거부(D4). 도구 형식 kInkling2 추가 지시(D1) |
| I3b 도구 호출 형식(D1) | 완료, 검토 2회 통과 | [I3B-BRIEF.md](I3B-BRIEF.md) | Qwen·DeepSeek 문법 불변 확인 포함 |
| I4 KV 캐시 트리 | 완료, 검토 통과 | [I4-BRIEF.md](I4-BRIEF.md) | [I4-AUDIT.md](I4-AUDIT.md). 저장 지점 고정 164 MiB, 되감기 ~27.5k 토큰 한도(I6에서 해결) |
| I5 KVarN | 완료, 검토·재검토 통과 | [I5-BRIEF.md](I5-BRIEF.md) | 기본값 fp16 유지, I8에서 품질 측정 후 결정 |
| I6a Inkling 메모리 필요 시 매핑·페이지 빌림 | 완료, 검토·재검토 통과 | [I6A-BRIEF.md](I6A-BRIEF.md) | 32 GiB/세션·되감기 한도 해결 |
| I6b 공유 캐시 최적화(#1271 #1275 #1291 #1448 #1471 등) | 완료, 검토·재검토 통과. #1291은 I8 뒤 별도 항목 | [I6B-BRIEF.md](I6B-BRIEF.md) | Flash-Next에도 적용, 회귀 확인 필요 |
| I7a 공식 정밀도 DSpark·BF16 빠른 경로(D3, D4) | 완료, 검토 통과 | [I7A-BRIEF.md](I7A-BRIEF.md) | 검증은 정확 유지 |
| I7b 우리 최적화(typical acceptance, n-gram, pins) | 완료, 검토 2회 통과 | [I7B-BRIEF.md](I7B-BRIEF.md) | typical 기본 꺼짐(I8에서 결정), prompt lookup 이미 있음, 읽기 버퍼 고정 메모리, 장치 점검 추가 |
| I8 통합 검사 | 완료 (06:30–12:01, 4구간, 매 구간 운영 복구) — [I8-RESULTS.md](I8-RESULTS.md) | [I8-CHECKLIST.md](I8-CHECKLIST.md) | 운영 적용은 사용자 확인 후 |
| I8 긴 문맥 어긋남 확인 | 엔진 오류 못 찾음([I8-LONGCTX-NOTES.md](I8-LONGCTX-NOTES.md)): 정답(bf16) 자체 반올림 + 민감한 사용자 글. 짧은 글은 f32 정답과 2e-6. 긴 글 f32 정답 비교 완료(12:10): 엔진이 bf16 정답보다 f32에 더 가까움, 처음 34–43행은 f32와 짧은 글 수준 일치 후 한 번 갈라짐 → 버그 아님 | [I8-LONGCTX-BRIEF.md](I8-LONGCTX-BRIEF.md) | 가중치 무관(UD-Q4도 같음). 운영은 작업 끝날 때까지 꺼 둠(사용자 허락) |
| I9 속도 개선: MXFP8 직접 계산 + WMMA 미리 읽기 + 초안 Q8_0 + 동시 처리 | 1단계 완료 (r1–r6, 검토 통과): 미리 읽기 4k 649→1,709, 33k 첫 글자 54.7→22.8 s, DSpark 32k 56.5→63.0. 미리 읽기는 계산 한계의 36 %, 4비트 전문가 미리 읽기가 다음 후보 | [I9-BRIEF.md](I9-BRIEF.md) | 20–23층 전문가를 BF16(8.2 GB) 대신 공식 MXFP8 그대로(4.3 GB, 무손실) 저장·계산. 주의 계산 BF16(3.2 GB)·BF16 행렬 곱 속도도 함께 검토 |

| I10 속도 2차 | 본류 Inkling 개선 9개는 이미 들어와 있음. 4비트 전문가 미리 읽기 개선(비트 동일), 커밋 a59d7f25 | [I10-BRIEF.md](I10-BRIEF.md) | 읽기 3.2만 1,539→1,611 |
| I11 생각 관련 수정 | 완료, 커밋 7f08a850 | [I11-BRIEF.md](I11-BRIEF.md) | `</think>` 새는 버그, 생각 끄기 시험 옵션, 생각 여러 번·순서 보존 |
| I12 통합 시험 + 운영 전환 | 완료, 운영 Inkling(4 × 52만, k6v6, DSpark, typical on), 커밋 598d196d | [I12-BRIEF.md](I12-BRIEF.md) | 다른 모델 회귀 없음(실패는 이전 버전도 같음) |
| I13 대화 끝 캐시 저장(디스크 간격 예외) + 본류 캐시 수정 #1474–#1480 | 진행 중 | [I13-BRIEF.md](I13-BRIEF.md) | 공유 경로 |
| I14 덜 찬 상자 빈칸 작업 줄이기 | 코드 완료, GPU 시험 대기 | [I14-BRIEF.md](I14-BRIEF.md) | 비트 동일 목표 |
| I15 100만 문맥 × 4, 공용 한도 50 GB | 준비됨, 다음 GPU 시험에서 확인 후 적용 | [I15-CONTEXT-1M.md](I15-CONTEXT-1M.md) | 사용자 승인 |
| I16 주의 계산 8비트(선택) + 단어 선택 설정 비교 | 진행 중 | [I16-BRIEF.md](I16-BRIEF.md) | 기본값은 시험 뒤 사용자 결정 |

## 다음 계획 (사용자 지시 2026-11-29)

- **백그라운드 캐시 복원(본류 #1291, #1299):** 한 대화의 캐시를 복원하는 동안 다른 대화의 글 쓰기가 멈추지 않게 복원을 GPU 복사 장치로 옮긴다. 본류 측정: 2.2 GB 복원 중 2.6 s → 0.2 s. 모든 모델 공통. I13–I16 시험이 끝난 뒤 시작.
- 본류의 작은 공통 개선(#1332 HTTP·SSE 지연, #1450, #1466, #1467): 함께 검토.
- **Flash-Next 같은 조건 비교(사용자 승인 2026-11-30):** Flash-Next를 새 판으로 바꾼 뒤, 같은 Unsloth UD-Q4 파일과 같은 측정법(`tools/bench/model-bench.py`, 본류 `docs/internal/models/qwen3.8-flash-next/BENCHMARKS.md` 방식)으로 본류 최신 main과 우리 판을 나란히 잰다. 우리 쪽이 느린 항목은 원인을 찾아 고친다. EXL3(HC) 입력 처리가 1,502–1,523으로 본류 UD-Q4 1,801보다 약 15 % 낮은 것이 파일 형식 때문인지 가린다.
- Production은 I17 뒤 Flash-Next(새 판)로 되돌린다(사용자 2026-11-30). Inkling 1M + 50 GB 설정은 저장소에 준비만 해 둔다.

작업 방식(2026-11-29): 구현 작업자 → 별도 Claude 검토 작업자 → 수정 → 재검토.
Codex 검토는 쓰지 않는다. 어려운 문제만 Fable에게 의견을 묻는다.

알려진 한계: Inkling response_format 문법에 교차 수 제한(kMaxConjunctions) 없음(다른 모델과 같음, 공유 요청 코드 변경 필요해 보류).

I6b로 넘길 것: Flash-Next `ScratchArena::MapTransient`가 같은 주소에 다시 매핑하면서 장벽(translation flush)을 쓰지 않음. 본류 측정상 해제된 페이지에 닿을 수 있음(D-I6a-3).

전체 CPU 테스트(2026-11-29, I7b 뒤): 190개 중 기존 실패 3개(serve_cli_test 도움말 문구, exl3_quant_tools_test HC 패치 기준, kernel_resources_test 디버그 빌드 한도)는 이번 작업과 무관.
