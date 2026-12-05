# upstream v0.35 / Kyojin / exllamav3 가져오기 계획 (V-series, 2026-11-20)

검토 범위는 세 가지다.
- gufo-org/gufo `6d793814`(v0.31.0)부터 `upstream/main` `3e3708b5`(v0.35.0, 11-19)까지, 커밋 114개.
- Kyojin `656dab5..HEAD`.
- exllamav3의 최근 6~8주.

조사 보고서 원문은 `plan/upstream-sync2/survey-upstream.md`와 `survey-kyojin-exl3.md`에 있다. 이전 범위(U-series)의 결과는 `plan/upstream-sync/`에 있고, 거기서 미룬 U2-4는 그대로 미룬다.

## 원칙

- `plan/upstream-sync/PLAN.md`의 원칙을 그대로 따른다.
  - 전체 merge는 하지 않는다. 골라서 cherry-pick하거나 손으로 이식한다.
  - 커밋 제목에 upstream PR 번호를 적는다.
  - 항목마다 구현 → 두 번째 리뷰어 검토 → 수정 → 재검토를 하고, 반복 중에는 빌드와 CPU 단위 테스트만 돌린다.
  - 묶음이 끝나면 GPU 통합 패스를 한 번 한다.
- `tools/exl3_quant/hc/`와 `plan/exl3/HC-Q8-CALIBRATION.md`는 건드리지 않는다.
- 운영 반영은 사용자 확인 뒤에 한다. 백업은 `~/projects/_backup`에 둔다.
- `~/projects/_ai.tools`의 코드와 이미지(`ai-tools/*` docker 이미지 포함)는 실행하지 않는다.

## V0 비용표 재보정 (구현 완료, GPU 속도 확인은 V1 패스에서)

- `mtp_costs.hpp`를 운영 c03 EXL3 / K4V4 / YaRN 4 조건으로 다시 쟀다(`build/b1/cost-20261120/`).
- probe에 `--kv-cache-type`을 추가했고, `--batch`를 반영하게 했다.
- 결과는 KNOWHOW "MTP cycle-cost table recalibrated"에 있다.

## V1 작은 버그 수정 (1묶음)

| # | 출처 | 내용 | 방법 | 우리 쪽 위치 |
|---|---|---|---|---|
| V1-1 | 800ce328 (#1230) | MTP batch compact tail의 inject 행이 `xn`(=mtp_h)과 겹치는 GPU race | 손 이식 7줄 | `runtime/executor_batch.cpp:469-487` |
| V1-2 | 6ecfa504 (#1249) | GPU가 읽는 host 버퍼를 compaction 대상에서 빼기: anonymous pages + io_uring 장기 pin + hipHostRegister, 실패하면 hipHostMalloc | cherry-pick, 우리 쪽 raw hipHostMalloc 호출부 변환, pin 성공 바이트 로그 | `src/core/hip/host_allocations.*`, `inference_backend.cpp:1155`, `qwen/hip/arena.cpp:1275` |
| V1-2b | 같은 항목 | 컨테이너에서 pin이 실제로 성공하게 하는 설정(`--ulimit memlock=-1`, io_uring을 허용하는 seccomp 프로필) | 시험 창에서 후보 서버에만 적용하고, 운영 반영은 확인 뒤에 | 감독 스크립트 |
| V1-3 | 4e95aecb (#1146) | tool-call 숫자를 모델이 쓴 그대로 돌려주기(캐시 재사용) | cherry-pick | `src/core/json.*`, `openai_chat.cpp` |
| V1-4 | 390639b3 (#1273) | host 여유분을 CmaFree와 4 GiB 중 큰 값만 빼도록(지금은 둘 다 빼서 약 4 GiB 손해) | 손 이식 약 25줄 | `text_model_runner.cpp:108-129, 211` |
| V1-5 | 53193819 (#1168) | JSON 숫자를 16자리로 제한(llama.cpp와 같음) | cherry-pick | `src/core/json_constraint.cpp:179-184` |
| V1-6 | 72442dce (#1102) | `</parameter>`로 시작하는 값을 한 호출로 읽기 | 경로를 바꿔 cherry-pick | `src/models/qwen/chat_template.cpp:433` |
| V1-7 | 49b5df18 (#912) | batch 관측 뒤 낡은 MTP backoff 해제 | 손 이식 약 15줄 | `mtp_policy.hpp:80-112`, `engine.cpp` |
| V1-8 | fe2694bc (#1104) | 레코드 표가 가득 차 굳는 것을 막기(stale victim) | cherry-pick | `src/cache/retention.cpp:402` |
| V1-9 | 77621b27 (#1181) | capture가 끝난 prefill이 peer 앞에서 재개 | 손 이식 8줄 | `text_generation_scheduler.cpp:2631` |
| V1-10 | 3016d652 (#1117) | snapshot 복사를 host 등록 경계에서 나누기 | cherry-pick | `src/core/hip/snapshot_copy.hip` |

**V1 GPU 통합 패스**
- 후보와 운영(runtime-20261120a)을 운영 설정으로 비교한다. 시험 디스크 캐시를 쓰고, 끝나면 운영을 복구한다.
- 기능: functional `batch`, `cache`, tool-schema 묶음, `pi_agent.py` 한 번, `mtp_sampling`/session batch 테스트.
- 속도:
  - C1 sampled와 greedy, C4, 문맥 d0과 약 128K. 요청·단계별로 5%/10 ms 기준.
  - 4세션 MTP 수락률(V1-1, V0).
  - compaction_proactiveness 20과 50에서 MTP(V1-2), pin 성공 로그 확인.
  - U4-3 hang loop 한 번.

**V1 후속 (2026-11-20 완료).** 지시서는 `V1-FOLLOWUP-BRIEF.md`, 결과는 KNOWHOW "Short-replay and cancelled-conversation cache misses fixed".
- 짧은 대화를 다시 보내거나 끊긴 대화를 이어 갈 때 캐시를 놓치던 문제를 고쳤다. 원인은 두 가지였다.
  - 저장이 끝나기 전에 재요청이 들어와 그냥 처리됐다.
  - 생성을 끊으면 저장 대기 중이던 사본이 먼저 지워졌다.
- functional runner는 이제 항상 디스크 캐시를 켠다.
- `CheckServingEos`의 기대값을 지금 구조에 맞게 고쳤다.
- 복구한 도구 호출의 숫자는 숫자마다 정확한 canonical 철자로 검사한다(`1.0`과 `1e-7`을 함께 쓴 경우, 2^53을 넘는 정수).

## V2 속도 개선 (2묶음, 중간 크기)

| # | 출처 | 내용 | 비고 |
|---|---|---|---|
| V2-1 | 850b5271 (#1158) | 다시 토큰화한 답이 다르게 쪼개져도 live frontier를 그대로 잇기(에이전트 대화의 재-prefill 줄이기) | 손 이식 약 250줄, `continue_final_message`와 함께 시험 |
| V2-2 | bd6b0fdd (#1128) | 중첩 tool 객체의 기본값을 llama.cpp에 맞추기 | 손 이식 약 120줄 |
| V2-3 | 0a473ebf (#1288), cc405337 (#1290) | 짧은 새 대화에 보존 유예, 편집 기록 유지 | 손 이식 약 55줄, retention replay로 확인 |
| V2-4 | a33323f2 (#1209) | 초안 head prefix의 4비트 사본(upstream C1 sampled +2.6%) | 300~400줄, EXL3 K8에서 바로 변환 |
| V2-5 | 11a51d2f (#1285) | 디스크 복원 전에 backing을 미리 확보(서버 스레드 GiB당 약 57 ms 멈춤 제거) | 약 100줄 |
| V2-6 | 70bd0fda (#1205) | 디스크 payload fsync를 동시에 | 약 130줄 |
| V2-7 | exllamav3 47d42fe | 빈도 순 초안 어휘, 크기는 miss율 기준 | 추정 C1 MTP +4~6%(측정 아님), 한국어·코드 수락률 확인 필요 |
| V2-8 | fdbc654e (#1270) | 공유 branch point를 192토큰에서 학습 | 약 10줄, GDN 상태 크기 때문에 효과 불확실 |
| V2-9 | franzmoca e2ecbf12, 41d7d621 | prompt-lookup 복사가 다른 일치와 어긋나는 곳에서 멈추기 | 약 50줄, 숫자 없음 |

**V2 결과 (2026-11-20).** KNOWHOW "V2 upstream v0.35 medium items, combined pass" 참고.
- V2-1, V2-2, V2-4, V2-6, V2-8, V2-9가 들어갔다. V2-7은 판단 로직만 넣고 연결하지 않았다. V2-3과 V2-5는 지금 구조에 해당하지 않아 [보관](../archive/deferred/README.md)으로 옮겼다.
- V2-4의 4비트 초안 헤드는 샘플링 초안에만 쓴다. 혼자 쓸 때 샘플링 생성이 +2~16% 빨라졌고, 온도 0 생성과 4명 동시 생성은 그대로다.
- 후속:
  - (V2-F1) 생각 과정을 빼고 대화를 다시 보내는 클라이언트는 턴마다 최대 약 2K토큰을 다시 계산한다. 직전 요청의 질문 끝 지점을 남기는 방법을 찾는다(`cache-growth`의 drop/discard 경우).
  - (V2-F2) V2-7을 실제로 연결한다. 모은 행 버퍼, 장치 재배치, 부분 어휘의 4비트 사본이 필요하다.
    - **보관 (2026-12-05).** 연결하지 않은 upstream 기능이라 판단 로직(`dynamic_draft_vocab.hpp`)과 그 시험을 [보관](../archive/deferred/README.md)의 `plan/archive/deferred/dynamic-draft-vocab/`로 옮겼다. 다시 연결할 때 거기서 꺼낸다.

## V3 큰 항목 (3묶음, 각각 따로 시험)

| # | 출처 | 내용 | 비고 |
|---|---|---|---|
| V3-0 | 우리 (V2-F1) | 생각 과정을 빼고(drop/discard reasoning) 대화를 다시 보내는 클라이언트가 턴마다 최대 약 2K토큰을 다시 계산하는 문제 | 사용자 요청으로 3묶음 맨 앞에 둔다. `cache-growth` drop/discard 경우로 확인 |
| V3-1 | 2e50748f (#1265), 425e3513 (#1274), #1251의 arena 부분 | 혼자 들어온 긴 입력을 14K 행 pass로, 넓은 scratch는 그 동안만 매핑 | upstream 28K~85K 입력 prefill +2~7%. 우리 16K 실험은 +2.8%였지만 +6.38 GiB 때문에 기각했는데, 이 설계가 그 문제를 없앤다 |
| V3-2 | Kyojin 9f1b368, 2484e31 (+ 우리 da021c03) | typical acceptance 재도입. 복사 초안은 exact, 12-gram 반복 거부, 루프 신호 뒤 exact 창, `</think>` 뒤에만 완화하는 선택 | U5에서 sampled +2.5~27.6%. 11-10 반복 재현(숙소 후기)을 통과해야 하며 opt-in으로 시작 |
| V3-3 | exllamav3 805caee, Kyojin loopguard | 반복 감지: 멈추거나 열린 think를 닫기 | 두 모델이 함께 쓰는 scheduler에 넣는다. 코드·JSON 오탐 때문에 opt-in |
| V3-4 | exllamav3 0244652, Kyojin fce7501 | GDN 상태를 FP16으로 저장하고 FP32로 계산 | Kyojin 27B 8×16K decode +7.7%, KL 0.0004. 예전 BF16(#138)은 기각했으므로 27B에서 먼저 품질 확인. 캐시 형식이 바뀐다 |

**V3-0 결과 (2026-11-21).** 슬롯 안에 되돌아갈 지점을 둔다. `cache-growth`의 네 경우가 모두 통과하고, 속도 손해는 없다. KNOWHOW "V3-0: in-place rewind point" 참고.

**V3-1 접음 (사용자 결정 2026-11-21).** 이 포크는 슬롯이 비어 있으면 혼자 처리하는 prefill도 2,048토큰 단계로 끊는다(`kAdmissionPrefillTokens`, 775aaa2a). 운영은 4세션이라 넓은 pass가 실제로 일어나지 않는다.
- 끊는 단위를 키우면 새로 들어온 요청이 넓은 pass 한 번이 끝날 때까지 기다린다. 첫 글자까지 0.5~1.5초이던 것이 5~10초로 늘어난다.
- 얻는 것은 입력 처리 +1~3%뿐이다(8K +1.3%, 16K +2.8%).
- 기반 코드(9b75c8df: scratch arena, pass 폭별 executor carve)는 남겼다. `wide_batch == 0`이면 버퍼 크기가 예전과 같다.

**V3-2, V3-3 결과 (2026-11-21).** 둘 다 켜야 동작하고, 기본값은 꺼짐이다. typical acceptance를 켜면 혼자 쓸 때 샘플링 생성이 +8~23%, 긴 입력 뒤 생성이 +17~25% 빨라졌다. 11-10 숙소 후기 이미지 재현은 4/4 루프 없이 끝났다. 운영 기본값으로 켤지는 장시간 시험 뒤 사용자에게 묻는다. KNOWHOW "V3-2 typical acceptance with loop guards" 참고.

**V3-4 결과 (2026-11-21): 기본값으로 쓰지 않는다.** `--recurrent-state fp16`을 쓸 수 있지만 기본값은 fp32 그대로다.
- 27B는 FP32와 거의 같다(생성 KL 0.0003, 1등 토큰 일치 99.6~100%).
- Flash-Next는 1등 토큰이 7% 바뀌고(KL 약 0.015) 같은 답이 18~21토큰 뒤 갈라진다. 얻는 속도는 생성 0~5%뿐이다.
- 27B 속도는 재지 않았다. KNOWHOW "V3-4 FP16 recurrent state" 참고.

**V3 마무리 (사용자 결정 2026-11-21, V3 항목을 모두 끝낸 뒤 한꺼번에 한다).**
- 쉬는 동안 자동 정리: 몇 분 동안 쉬는 대화의 rewind point를 디스크에 쓰고, 그 메모리를 비운다.
- 장시간 시험 1~2시간(`build/b1/soak/soak.py`, `ana.py`): 대화 6개, 4세션.
  - 11-18 같은 장애(저장 실패, 요청 실패, 메모리 부족)가 하나라도 나오면 운영에 넣지 않고 원인부터 고친다.
- 2묶음 항목별 측정(V2-1, V2-8, V2-9)도 이때 한다. 손해가 있는 항목은 되돌린다.

**V3 마무리 결과 (2026-11-21).**
- 쉬는 대화 자동 정리(e01e8ead): 5분 쉰 대화의 되돌림 지점을 디스크에 쓴 뒤 비운다. 단독 확인에서 동작했고, 다음 질문은 디스크에서 이어 59토큰만 다시 계산했다.
- 90분 장시간 시험: 요청 1,021개, 오류 0개, 저장·메모리 경고 0개. 남은 메모리는 15GB 안팎으로 일정했다.
- Pi 8/8.
- V2-1, V2-8: 껐을 때와 다시 계산하는 양과 시간이 같다. 손해가 없으므로 남긴다.
- V2-9: 얻는 것이 없고 조금 느려서 되돌렸다.
- KNOWHOW "V3 wrap-up" 참고.
- 운영 반영 (사용자 결정 2026-11-21): runtime-20261121a. Flash-Next는 typical acceptance를 기본으로 켰다.

## 하지 않는 것

[보관 문서](../archive/deferred/README.md)로 옮겼다.
