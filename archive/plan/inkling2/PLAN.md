# Inkling 2 Mini 이식 계획

공식 Inkling 2 Mini(`thinkingmachines/Inkling-2-Mini`)를 우리 포크(`namote/gufo`,
`ai-tools/port-u4f`)에서 Flash-Next·27B와 같은 프로그램으로 돌린다. 목적은
속도가 아니라 **공식 무게 그대로, 정확하게** 돌리는 것이다. 그 위에 우리 캐시
구조와 KV 압축, 본류와 우리 최적화를 차례로 얹는다.

작성 2026-11-29. 측정 결과는 이 문서가 아니라
[GFX1151 know-how](../../docs/GFX1151-KNOWHOW.md)에 기록한다.

## 1. 정해진 것

- **우리 포크로 옮겨 온다.** 본류(`gufo-org/gufo`)를 따로 빌드해 별도 서버로
  띄우는 방식과 본류 374개 커밋 통째 합치기는 하지 않는다. 따로 띄우면 우리
  캐시 개선(되감기 지점, 쉬는 대화 해제, 디스크 저장 줄 수정)을 못 쓰고 코드가
  두 벌이 된다. 통째 합치기는 Flash-Next 코드가 크게 흔들린다.
- **기준은 공식 무게다.** 본류가 쓰는 unsloth `UD-Q4_K_XL`은 주의 계산 무게와
  20–23번 층 전문가를 Q8_0으로 다시 줄인 파일이라 기준으로 쓰지 않는다.
  추론 최적화에 적용하는 엄격함을 모델 파일에도 똑같이 적용한다.
- **공식 파일을 우리가 직접 GGUF로 바꾼다.** 본류와 같은 llama.cpp 형식
  (`inkling2_loop`)을 쓴다. unsloth `UD-Q8_K_XL`은 우리 변환 결과를 비트 단위로
  맞춰 보는 비교용으로만 쓴다.
- **양자화(더 줄인 파일)는 이 계획 밖이다.** 필요해지면 같은 품질 잣대로 따로
  판단하고, 하기 전에 먼저 묻는다.

## 2. 확인된 사실 (2026-11-29)

### 공식 파일

`~/projects/models/llm/inkling-2-mini-official/` (본 파일 18.2 GiB, `mtp.safetensors` 0.6 GiB).
`hf_quant_config.json` 기준 텐서 묶음:

| 묶음 | 텐서 수 | 공식 형식 | GGUF로 옮길 때 |
| --- | --- | --- | --- |
| 주의 계산·임베딩·출력층·이미지 부분 등 | 993 | BF16 | 그대로 복사 |
| `attn_res` 질의, 라우터 bias, 반복 조절값 등 | 74 | F32 | 그대로 복사 |
| 0–19번 층 전문가 `w13`/`w2` | 40 | NVFP4: E2M1 값, 16개마다 E4M3 배율, 텐서당 `outer_scale_denominator` 1개, 전문가별 `amax` | 4비트 값·배율 그대로, 전문가별 전체 배율을 따로 담음 |
| 20–23번 층 전문가 | 8 | MXFP8: E4M3 값, 32개마다 UE8M0 배율 | BF16으로 풂(값 보존, 약 +4 GB) |
| `unembed` | 1 | BF16(출력 F32) | 그대로 복사 |

- 공식 설정은 NVFP4/MXFP8 전문가 계산에서 **입력값도 줄이라고 요구**한다.
  NVFP4는 토큰별 16개 단위, 배율 규칙 `fouroversix_mae`. MXFP8은 32개 단위다.
  gfx1151에는 FP4 곱셈 장치가 없다. 본류 엔진은 입력값을 int8(32개 단위)로
  줄인다. 그래서 무게가 같아도 결과가 NVIDIA 공식 실행과 비트까지 같지는 않다.
- GGUF NVFP4 묶음(`block_nvfp4`): 64값, UE4M3 배율 4개(16개마다) + 32바이트.
  ggml은 배율을 `e4m3/2`로 해석한다(`ggml_hip_ue4m3_to_fp32`). 그래서 배율 비트를
  그대로 옮겨도 되는지, 전체 배율에 2배를 넣어야 하는지 확인해야 한다.

### unsloth GGUF (앞부분 40 MiB만 받아 확인)

| 파일 | 0–19번 층 전문가 | 20–23번 층 전문가 | 나머지 |
| --- | --- | --- | --- |
| `UD-Q4_K_XL` (본류 지원 대상, 16.4 GB) | NVFP4 + `ffn_*_exps.scale` F32[128] | Q8_0 | 대부분 Q8_0 |
| `UD-Q8_K_XL` (21.3 GB) | NVFP4 + `ffn_*_exps.scale` F32[128] | BF16 | BF16/F32 |

llama.cpp 변환은 NVFP4를 그대로 옮기고 전문가별 전체 배율을 F32[128] 텐서로
따로 둔다. 우리 변환도 같은 배치를 쓴다.

### 본류 구현

- `src/models/inkling2/` 76개 파일(약 3.2 MB).
  - 출처: `headbouyJB/inkling2-gufo`(MIT).
  - 엔진·커널·DSpark 초안·이미지 부분·토크나이저·대화 틀·도구 호출 형식을 포함한다.
  - 정답 비교 도구는 `tests/oracle/llama_dump.cpp`(libllama)다.
- 지원 파일은 unsloth `8078d149`의 `UD-Q4_K_XL`, `mmproj-BF16`,
  `dspark-Inkling-2-Mini-Q8_0`뿐이다. 공식 safetensors는 읽지 않는다.
- **우리 포크에 없는 확장 연결층 위에서 돈다.** 이 연결층은 본류 #922 이후에
  생긴 확장 공개 API이고, 우리 포크는 그 전인 #850에서 갈라졌다.

  | 경로 | 파일 수 | 크기 |
  | --- | --- | --- |
  | `include/gufo/ext/` | 197 | 144 KiB |
  | `src/ext/` | 18 | 127 KiB |
  | `src/mem/` (세션 상태 선언, 필요할 때 매핑) | 13 | 59 KiB |
  | `src/sched/` | 5 | 16 KiB |

  Inkling이 직접 쓰는 헤더는 `ext/adapter`, `component_cache_resources`,
  `experimental/state_memory`, `experimental/weight_upload`,
  `experimental/admission_query`, `gguf_reader`, `gguf_identity`, `host_budget`,
  `image`, `json`, `prompt_lookup`, `registry`, `sampling`, `snapshot_copy`,
  `state`, `text`, `transfer_pool`, `platform/prefault`, `sha256`과 생성 헤더
  `generated/inkling2_constants`다.
- 큰 BF16 행렬(20–23번 층 전문가, 주의 계산)을 계산하는 경로가 본류 엔진에
  있는지는 아직 확인하지 않았다. 본류 엔진에서 BF16은 작은 텐서용 경로만 확인했다.

### Inkling 상태 구조 (캐시 설계에 중요)

- 24층 중 20층은 앞 1,024토큰만 보는 층, 4층(5·11·17·23)은 전체를 보는 층이다.
- 6–17번 층을 3번 반복한다. 그래서 전체를 보는 층은 8번 들르고(K/V 버퍼 16개),
  창 고리는 80개다. 짧은 합성곱 기록과 DSpark 초안 상태도 있다.
- Flash-Next와 마찬가지로 아무 토큰에서나 잘라 쓸 수 없다. 저장 지점에서만
  다시 시작한다.

## 3. 단계

순서는 I0 → I1 → I2 → I3 → I4 → I5 → I6 → I7 → I8이다. 먼저 정확하게 돌아가게
만든 뒤 그 위에 캐시·압축·최적화를 얹는다. 단계마다 구현 → 두 번째 검토자(Codex)
검토 → 수정 → 재검토를 거친다. GPU 검사는 I8에서 한 번에 한다(규칙은 §5).

### I0. 공식 계산식과 정답 기준

- transformers `inkling2_loop` 구현을 읽고 다음을 문서로 정리한다.
  - NVFP4 역양자화 식: `weight_scale`, `outer_scale_denominator`, `amax`
    (`weight_scale_format: amax_denominator`)를 각각 어떻게 쓰는가.
  - MXFP8 역양자화 식(32×32 묶음 표기와 배율 텐서 [*, 72] 배치의 관계).
  - 입력값 줄이기 규칙(`fouroversix_mae`, 토큰별 amax).
  - 반복 조절값, `attn_res`, 짧은 합성곱, 상대 위치 bias, clip, softcap,
    출력층 F32 출력.
- 정답 도구 두 개를 둔다.
  - **R-A (공식 무게 기준).** transformers로 공식 무게를 CPU에서 계산한다.
    입력값은 줄이지 않고 BF16/F32로 계산한다. 짧은 프롬프트의 토큰별 logits를
    덤프한다. 이 단계에서 Python venv를 새로 만든다(`_ai.tools`·`ai-tools/*`
    이미지는 쓰지 않는다).
  - **R-B (공식 수치 흉내).** R-A에 입력값 NVFP4/MXFP8 줄이기를 넣은 판이다.
    NVIDIA 실행에 가장 가까운 기준이다.
- 비교 수치는 KLD, 첫 순위 일치율, 탐욕 생성 토큰 일치 길이로 한다.
- 합격선은 I3에서 R-A와 R-B의 차이, 본류 `UD-Q4_K_XL`과 R-A의 차이를 잰 뒤
  정한다. 숫자를 미리 정하지 않는다.
- 완료 조건: 계산식 문서 `plan/inkling2/FORMAT.md`가 있고, R-A와 R-B 덤프 도구가 있다.

### I1. 변환기 `tools/inkling2/convert.py`

- 공식 safetensors를 GGUF로 바꾼다(llama.cpp `inkling2_loop` 이름·배치·메타데이터).
  - BF16·F32 텐서는 그대로 옮긴다. 전치나 배치 변경만 한다.
  - NVFP4는 E2M1 값과 16개마다 배율을 그대로 옮기고, 전문가별 전체 배율을
    `ffn_*_exps.scale` F32[128]로 둔다. ggml의 `/2` 해석은 I0 식으로 맞춘다.
  - MXFP8은 BF16으로 푼다.
  - 대화 틀, 토크나이저, 특수 토큰은 공식 파일에서 가져온다.
- `mtp.safetensors`는 DSpark GGUF(llama.cpp `dflash` 배치)로 바꾼다. 정밀도는
  공식 그대로이고, unsloth처럼 Q8_0으로 줄이지 않는다.
- 이미지 부분은 mmproj GGUF로 바꾼다(BF16).
- **자체 검사.** 쓴 GGUF를 다시 읽어 모든 텐서를 공식 값과 비교한다.
  - NVFP4는 비트로 비교하고, 역양자화한 값도 I0 식으로 비교한다.
  - MXFP8에서 푼 BF16은 공식 역양자화 값과 같아야 한다.
- **교차 검사.** unsloth `UD-Q8_K_XL`과 `mmproj-BF16`을 받아 텐서별로 비트 비교한다.
  다르면 어느 쪽이 I0 식에 맞는지 가린다.
- CPU만 쓴다. 출력은 `~/projects/models/llm/inkling-2-mini-gufo/`이고 sha256을 기록한다.

### I2. 확장 연결층 이식

- Inkling이 쓰는 확장 공개 API(`include/gufo/ext/`)와 그 구현(`src/ext/`,
  필요한 `src/mem/`·`src/sched/`)을 **Inkling이 쓰는 만큼만** 가져온다.
- 연결층 뒤쪽은 우리 core·캐시에 맞춘다. 특히 다음 둘이 중요하다.
  - `ext/adapter`·`component_cache_resources`는 우리 `component_text_cache`
    (되감기 지점, 쉬는 대화 해제, 디스크 저장 줄)로 연결한다.
  - `state_memory`(세션 상태 선언, 필요할 때 매핑)는 우리 메모리 구조 위에
    올린다. 본류 방식을 그대로 들일지, 우리 방식에 맞춰 감쌀지는 이 단계에서
    설계 문서로 정한다.
- Flash-Next·27B 코드 경로는 바꾸지 않는다. 바꿔야 하면 그 이유와 영향을 적는다.
- 완료 조건: 연결층이 빌드되고, 연결층 CPU 테스트가 통과하고, 기존 CPU 테스트가
  모두 통과한다.

### I3. Inkling 엔진 이식과 정확도

- 본류 `src/models/inkling2/`를 가져온다. 본류 Inkling 최적화(단계 3)는 대부분
  여기서 같이 들어온다.
  - 같은 패스 안에서 저장 지점 잡기
  - 4,096토큰 단위 미리 계산
  - 이미지 부분 속도 개선
  - DSpark 초안
  - MALL 미리 읽기
- 우리 GGUF(I1)를 읽게 한다. 지원 형식 확인(probe)에 BF16 큰 행렬을 추가하고,
  큰 BF16 행렬 계산 경로가 없으면 만든다. 우리 DSpark GGUF 정밀도도 지원한다.
- 정답 비교 도구를 R-A·R-B와 연결한다. 본류의 llama.cpp 정답 도구는 참고로만 둔다.
- 완료 조건: 빌드, CPU 테스트(토크나이저·대화 틀 golden, 무게 표, probe)가 통과한다.
  GPU 정확도는 I8에서 잰다.

### I4. KV 캐시: 트리처럼 이어 쓰기

Flash-Next와 같은 구조를 Inkling에 적용한다.

- 저장 지점(전체 보는 층 K/V 16개 + 창 고리 80개 + 합성곱 기록 + DSpark 상태)을
  우리 캐시 연결부로 저장·복원한다.
- 공통 접두와 갈라지는 지점을 배운다.
- 답을 고쳐 다시 보낸 대화를 위한 되감기 지점을 둔다.
- 쉬는 대화는 디스크에 쓴 뒤 해제한다.
- 디스크 저장 줄의 교체 규칙(7f5d13bb)을 그대로 쓴다.
- 창 고리는 1,024행이라 저장 지점마다 복사 비용이 작다. 전체 보는 층은
  페이지를 빌려 쓴다(본류 `BorrowRowsView`). 이 둘을 우리 원장(ledger) 계산에
  맞게 청구한다.
- `docs/KV-CACHE.md`에 Inkling 절을 추가한다.
- 완료 조건: 캐시 CPU 테스트(자르기 불변, 복원+꼬리 = 한 번에 계산, 되감기,
  쉬는 대화 해제)가 통과한다.

### I5. KV 압축(KVarN)

- 대상은 전체를 보는 층 K/V(16개 버퍼)다. 창 고리는 크기가 고정이라 대상에서 뺀다.
- 저장 형식을 바꿔 끼울 수 있게 하고(I3에서 자리를 마련한다), 27B·Flash-Next의
  KVarN 형식(k4v4/k4v2)을 붙인다. 반복으로 같은 층을 3번 들르는 점을 반영한다.
- 품질은 I0 기준으로 따로 잰다(긴 대화 포함). 기본값으로 둘지는 측정 후 정한다.

### I6. 본류 core 최적화 가져오기

본류의 캐시·메모리 개선 중 우리 구조에 없는 것을 하나씩 비교해 가져온다.

- 필요할 때만 상태 메모리 잡기와 RAM 캐시에 빌려주기(#1251, #1258, #1333)
- 메모리가 부족하면 RAM 캐시 돌려주기(#1275)
- 페이지 연결로 복원하기(#1308), GPU 복사 엔진으로 옆에서 복원하기(#1291)
- 디스크 저장 지점 병렬·선행 읽기(#1271), 확인 조회 묶기(#1448)
- 메타데이터 한도 도달 시 디스크 축출(#1471), 강등 뒤 플래그 정리(#1449)

우리 쪽에 같은 목적의 구현이 있으면 둘을 비교해 더 나은 쪽을 고르거나 합친다.
Flash-Next·27B에도 적용되므로 I8에서 두 모델도 회귀를 확인한다.

### I7. 우리 최적화 더하기

- typical acceptance(초안 받아들이는 방식)를 DSpark 검증에 적용한다.
- n-gram 이전 대화 초안과 DSpark 초안의 관계를 정한다(함께 쓰기 또는 고르기).
- 장치 메모리 고정(pins), 시간 분배 스케줄러를 적용한다.
- 각각 정확도가 유지되는지 I0 기준으로 확인한다.

### I8. 통합 검사와 운영

- 한 번에 묶어 검사한다.
  - 정확도: R-A·R-B 대비 KLD, 첫 순위 일치율, 탐욕 일치.
  - 대화 틀·도구 호출(`tests/functional`, `pi_agent.py` 재현)과 생각 수준(effort).
  - 긴 대화·캐시 묶음.
  - 속도 기준 측정.
  - Flash-Next·27B 회귀.
- 측정 전에 타이밍 사전 점검(재부팅 또는 캐시 비우기·압축, 디스크 여유, 빈 캐시)을 한다.
- 모든 결과를 KNOWHOW에 기록한다.
- 운영 서버 설정은 통과한 뒤 사용자 확인을 받고 바꾼다. 메모리 128 GB 안에서
  Flash-Next(113 GB)와 동시에 띄울 수 있는지, 아니면 27B처럼 바꿔 띄울지 이 단계에서 정한다.

## 4. 위험과 열린 질문

- **연결층 이식 크기.** 230개 파일 규모다. 필요한 만큼만 가져오는 경계를 I2
  설계 문서에서 먼저 정한다. 경계가 너무 커지면 다시 논의한다.
- **메모리 구조 충돌.** 본류 `mem::StateDeclaration`(필요할 때 매핑)과 우리 고정
  arena·ledger 방식이 다르다. 잘못 합치면 Flash-Next 메모리 동작이 바뀐다.
- **NVFP4 배율 해석.** ggml `/2` 해석과 공식 E4M3 배율 사이의 2배 차이를 어디서
  맞추는지 I0에서 확정한다. 배율 비트를 바꾸면 손실이 생긴다.
- **입력값 줄이기 차이.** AMD에서는 NVIDIA 공식 실행과 비트까지 같을 수 없다.
  R-A·R-B 두 기준으로 차이를 수치로 남긴다.
- **BF16 전문가 속도.** 20–23번 층 전문가가 NVFP4의 약 4배 크기다. 정확도
  목적이라 받아들이되 속도 수치는 기록한다.
- **라이선스.** Apache 2.0(모델), MIT(본류 Inkling 코드 출처). `THIRD_PARTY.md`와
  `LICENSE.inkling2`를 유지한다.

## 5. 규칙

- 단계별로 구현 → Codex 검토 → 수정 → 재검토를 거친다. 단계 중에는 빌드와 CPU
  테스트만 하고, GPU·모델·타이밍 검사는 I8에서 한 번에 한다.
- 빌드는 `build/b1/build.sh`로 한다. GPU 측정 중에는 CPU 빌드를 하지 않는다.
- `~/projects/_ai.tools` 코드와 `ai-tools/*` 이미지는 실행하지 않는다.
  `pgrep -f`/`pkill -f`도 쓰지 않는다.
- `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, 추적되지 않는
  `plan/research/*.md`는 건드리지 않는다.
- 백업은 `~/projects/_backup`에 두고 README에 적는다.
- 운영 변경은 사용자 확인 후에만 한다. 커밋은 한 줄 Conventional Commits, 자기 경로만 넣는다.
