# Deliver-to-Learn | KEEP GOING V10

**From Navigation to Adaptation — 길을 찾는 로봇에서 변화에 적응하는 로봇으로**

Physical AI Hackathon 2026, Team 01. 실외 배달로봇의 환경 변화 및 언어 조건에 따른 적응형 주행을 검증하는 교육용 PoC다. 실제 로봇 상용화나 범용 자율주행 성능을 입증한 프로젝트는 아니다.

## 1. Team

1조 Keep Going (킵고잉): 권영근, 박대성, 임현정, 설재찬.

## 2. Problem & business value

실외 배달로봇 제조사 및 운영사는 서비스 지역이 늘어날수록 공사, 혼잡, 임시 통행 제한 등 예외 상황에 대응해야 한다. 기존 경로를 재계산하는 것뿐 아니라 이동 가능 여부, 현재 지시, 환경 변화와 실행 경험을 반영하는 것이 목표다. 기존 Planner를 대체하지 않고 학습 기반 행동 생성과 결합한다.

사업 가설은 원격 관제 개입 및 신규 지역 데이터 수집 부담 감소다. 예시: 로봇 100대, 대당 하루 20건, 월 30일, 개입당 5분, 시간당 인건비 30,000원, 개입률 10%→5%, 추가 AI 비용 5원/건이라면 월 720만원(배송당 120원), 연 8,640만원의 순절감 가능성이 있다. 손익분기 기준으로는 개입률을 0.2%p만 개선해도 추가 AI 비용을 상쇄한다. 이는 실측값이 아닌 가정이며 개발비, 유지보수, 인력 재배치 등을 별도 검증해야 한다.

이미 실제 시장에서 벌어지고 있는 문제이기도 하다: 뉴빌리티×삼성물산(아파트 실증→서비스 확대, 삼성물산 뉴스룸 2026.01.21), 배민 딜리(B마트 실외배송, 공동주택 배송 확대 계획, The Korea Times 2026.11.25), Serve Robotics(White Castle×Uber Eats 미국 상용 서비스, 2026.03.11) 모두 배송 중 돌발 경로 변화에 매일 대응해야 하는 사업자다.

## 3. Core-thesis experiment — sudden disruptions, minimal human intervention

핵심 문제정의: *자율주행 배달로봇은 매일 다니던 길이라도 하역 작업으로 갑자기 막히거나 마라톤 때문에 임시 보행로가 안내되는 돌발상황에서, 사람 개입을 최소화하면서 스스로 판단해 경로를 재설계하고 배달을 완수해야 한다.* 아래 실험은 이 문장을 그대로 코드로 검증한다 (`scenario_experiment.py`, `scenario_sweep.py`, `render_scenarios.py`, `video_state_replay.py`).

**시나리오 2개** (둘 다 Hybrid 정책, 즉 VLA Diffusion 경로생성 사용, `events.json`에서 `source: Diffusion` 100% 확인):
- **하역 중 짐 적치**: 트럭이 짐을 내리는 동안 양쪽 통로가 동시에 막혔다가, 짐을 다 옮기면 6초 뒤 한쪽만 재개통 (단기 차단 — 하역은 몇 분~몇십 분 단위로 쌓았다 치우는 걸 반복하므로 상태가 계속 바뀐다)
- **마라톤 임시 보행로**: 평소 선호 통로가 그날 내내(재개통 없이) 막혀 대체 통로로 다녀야 함 (종일 차단)

(모델 내부적으로는 V9/V10 학습 당시의 `avoid construction` 비용 카테고리를 그대로 재사용한다 — 재학습 없음. 발표/서사에서는 "공사"보다 "상태가 자연스럽게 반복해서 바뀌는" 하역 적치 상황으로 설명한다.)

두 시나리오를 함께 둔 이유는 대조군 때문이다. 하나만 보면 "무정보는 위험하다"는 뻔한 결론만 나오지만, 둘을 나란히 비교하면 **같은 "사람 개입 0회" 조건에서 결과가 갈리는 이유**까지 설명할 수 있다 — 아래 참고.

**핵심 가설(기존부터 유지)**: 로봇이 상황 변화를 파악해 다음 행동을 고르면, 관제 개입과 대기 시간을 줄일 수 있다. 측정 지표: 배송 100건당 원격 개입 건수, 배송 건당 관제 대기 시간.

**이전 버전(V10 부록)과의 연결**: 이 실험은 완전히 새로 시작한 게 아니라, 팀이 이전에 이미 운영자 입력 모사/영상 판독 전달/상태 갱신 없음 3조건을 비교했던 부록 실험(운영자 36.5s, 영상 37.5s, 무업데이트는 미도착)의 한계를 직접 겨냥한다. 그 실험에서 이미 "차단이 충분히 길어야 상태 갱신의 효과가 드러났다. 짧은 차단에서는 세 조건 모두 도착했다"는 것을 발견했지만, 단일 사례였고 정확히 어느 길이부터 실패하는지는 검증하지 못한 채 남아 있었다. 이번 실험은 그 숙제를 폐쇄 시각 11가지 스윕 + 단기/종일 차단 2개 패턴으로 일반화해 풀었다.

**조건 4가지 비교** (인간 개입을 직접 수치화):
- **운영자(Operator)**: 사람이 즉시 정확하게 알려줌 — 빠르지만 인건비 발생
- **비전(Vision)**: 가상의 온보드 영상 피드. 2번 연속 확인돼야 "재개통" 신뢰, 신호가 끊기면 안전하게 "막힘"으로 간주(`video_state_replay.corridor_events` 히스테리시스) — 사람 개입 0회
- **무정보(None)**: 아무 업데이트도 못 받음 — 사람 개입 0회지만 위험 비교군
- **무정보+감쇠 기억(None+Decay)**: 아무 업데이트도 못 받지만, "막힘" 기억이 일정 시간(`memory_tau`) 뒤 저절로 사라지고 재확인함 — 사람 개입 0회, 센서/외부 입력도 0 (아래 "감쇠 기억" 절 참고)

### 정직성 체크: 단일 시행은 운일 수 있다

처음 한 번만 돌렸을 때 "무정보도 안전 도착 100%"로 나와서, 폐쇄 시작 시각을 1~7초 사이 11가지로 바꿔가며 반복 실행했다(`scenario_sweep.py`, kinematic+MuJoCo 백엔드 교차 검증). 결과:

- **하역(단기 차단)**: 폐쇄가 로봇이 이미 한쪽 통로를 고른 뒤(t≥4초)에 일어나면, 무정보 로봇은 **양쪽을 전부 "다시는 안 열릴 차단"으로 착각**하고 포기한다 — 테스트한 11개 타이밍 중 5개(약 45%)에서 완전한 배달 실패(`goal=0`). 충돌은 없었지만(safe=1) 목적지에 못 간다.
- **마라톤(종일 차단)**: 폐쇄가 한 번만 일어나고 다시 안 바뀌므로, 무정보 로봇도 결국 반대쪽으로 바꿔 성공하지만 매번 약 6.6초를 제자리에서 버둥대다 빠져나온다.

즉 **"나중에 다시 열릴 수도 있는" 단기 차단이, 무정보 로봇에게는 "종일 차단"보다 훨씬 위험**하다 — 임시로 기억한 차단을 다시 풀 방법이 없기 때문이다. 이건 우연이 아니라 구조적 이유다.

**대조군으로서의 의미**: 마라톤 시나리오가 없었다면 하역 시나리오의 실패가 "운 나쁜 타이밍" 때문인지 "구조적 결함" 때문인지 구분할 수 없었다. 같은 무정보·0회 개입 조건에서 하역은 실패하고 마라톤은 성공한다는 대조를 통해, 실패 원인이 "한 번 막힌 걸 영구 차단으로 기억하면 다시 열렸는지 확인할 방법이 없는" System 2의 특정 구조적 약점이라는 것을 증명할 수 있다 — "무정보는 항상 위험하다"는 막연한 주장이 아니라 "차단이 간헐적으로 풀릴 수 있는 경우에 구조적으로 위험하다"는 더 정확하고 방어 가능한 결론이다.

### 해결: 센서 추가가 아니라 기억 정책 수정 (감쇠 기억)

위 실패를 고치는 가장 직관적인 제안은 "센서/비전 입력을 추가하라"지만, 배달로봇은 이미 카메라가 있고 Physical AI 과제의 핵심은 하드웨어가 아니라 판단/행동 정책이다. 그래서 대신 `v10.py`의 `run()`에 `memory_tau` 파라미터를 추가해, "막힘" 기억(`known` 집합)을 **영구 제외가 아니라 시간이 지나면 자동으로 잊고 재확인하는 방식**으로 바꿨다 — 외부 정보/센서 입력은 그대로 0인 채로.

- 튜닝: `tau`가 로봇의 "실패→복귀→재시도" 한 주기(약 6.6초)보다 짧으면, 반대쪽을 한 번도 안 가보고 같은 쪽만 무한 재시도하다가 **오히려 마라톤 시나리오가 깨진다**(`tau=4` 테스트에서 재현, 90초 타임아웃으로 실패). `tau`를 그 주기보다 길게(8~20초) 잡으면 하역은 해결되고 마라톤은 부작용 없이 유지된다. `tau=10.0`으로 확정.
- 결과(MuJoCo, 실제 물리 시뮬레이션):

| 조건 | 하역 완료 시간 | 마라톤 완료 시간 | 인간 개입 | 비고 |
|---|---:|---:|---:|---|
| 운영자 | 26.8s | 17.1s | 1~2회 | 가장 빠름, 인건비 발생 |
| 비전 | 32.3s | 45.3s | 0회 | 안전, 신중해서 느림 |
| 무정보 | **실패(goal=0)** | 30.7s(6.6초 버둥거림) | 0회 | 타이밍 운에 좌우, 하역형 장애에서 구조적으로 취약 |
| **무정보+감쇠 기억** | **44.8s (해결)** | 30.7s (변화 없음) | 0회 | 새 센서 없이 코드 수정만으로 하역 실패 해결, 마라톤엔 부작용 없음 |

[결과 JSON](scenario_results/outcomes.json), [타이밍 스윕 JSON](scenario_results/sweep.json), [하역 3D 영상](scenario_results/construction_scenario_3d.mp4), [마라톤 3D 영상](scenario_results/marathon_scenario_3d.mp4). 영상/피드 라벨은 합성 데이터이며 실제 카메라 인식 결과가 아니다. 3D 영상은 감쇠 기억 추가 이전(무정보 3조건)만 담고 있다.

**이건 공짜가 아니다**: "센서 없이 해결했다"는 "비용이 없다"는 뜻이 아니다. 두 가지 대가를 치른다. ① **시간** — 정보가 없으니 다시 가서 직접 확인하는 거라, 네 조건 중 가장 느린 44.8초가 걸린다(운영자·비전보다 느림). ② **`tau=10s`라는 가정** — "막힘이 대략 이 정도 지나면 풀릴 수도 있다"는 설계 시점의 사전 지식을 집어넣은 것이다. 실시간 센서 입력을 없앤 대신 그 자리를 "시간에 대한 가정"으로 채운 셈이라, 이 가정이 틀리면(`tau=4s`에서 재현했듯) 오히려 더 나쁜 실패 모드(무한 재시도)로 이어질 수 있다.

## 4. System architecture

```mermaid
flowchart TD
 A[합성 환경 지도, 제한된 언어 조건, 배송 목표] --> B[System 2: 상태 판단, 실패 기억, 환경 갱신, 대기 및 재계획]
 B --> C[System 1: 기존 Planner 또는 V9 학습 기반 통로 선택]
 C --> D[V8 Diffusion waypoint 생성 또는 기존 경로 계산]
 D --> E[공통 안전 검사, 평면 주행 제어]
 E --> F[MuJoCo 실행 및 결과 기록]
 F --> B
```

- System 2: 코드 기반 Harness, 환경 변경에 따른 기억 초기화 및 경로 재계획. LLM 기반 실시간 추론 시스템은 아니다.
- System 1: V9의 32×32 합성 특징 지도 및 제한된 언어 조건 기반 통로 선택, V8의 CNN과 토큰 임베딩 기반 Diffusion(16개 XY waypoint), 안전 검증 및 경로 추종. Hybrid는 필요시 동일 통로의 전문가 경로로 대체할 수 있다.
- SWM 및 Qwen-VL은 별도의 시각 분석 탐색 실험이다. 현재 주행 루프나 모델 학습과 자동으로 연결되지 않았다.

## 5. Reproduce in Google Colab

1. [Google Colab에서 V10 열기](https://colab.research.google.com/github/yaho1230-png/Keep-Going-Deliver-to-Learn/blob/main/V10_Colab.ipynb)를 선택한다.
2. 수동으로 열려면 [V10_Colab.ipynb](V10_Colab.ipynb)를 내려받아 Colab에 업로드한다.
3. 런타임 유형을 T4 GPU로 변경한 후 런타임 → 모두 실행을 선택한다.
4. 설치 셀은 MuJoCo 3.2 이상 4 미만 및 영상 관련 패키지를 설치한다. 소스와 자체 학습 가중치는 노트북에 내장돼 있으며 재학습이 필요 없다. 모델 추론은 CPU, GPU는 EGL 3D 렌더링에 사용한다.
5. Benchmark 160회에서 `backend=mujoco`인지 확인하고, 3D 비교 영상을 재생한다.
6. 마지막 셀에서 `Keep_Going_V10_results.zip`을 다운로드한다. 렌더링 오류가 발생해도 Benchmark가 완료됐다면 마지막 셀은 별도로 실행할 수 있다.

로컬 실행은 저장소 최상위에서 아래 명령을 실행한다(Python, PyTorch, NumPy, pandas, MuJoCo, imageio, imageio-ffmpeg 및 EGL 환경 필요).

```bash
python v10.py --backend mujoco --cases 10 --out v10_results
python render_v10.py --out v10_results
# 물리 실행 후 상태 기록의 2D 재생 옵션
python render_v10.py --out v10_results --2d
```

`v10.py`는 로컬(Windows/macOS 포함)에서 바로 실행된다. 다만 `render_v10.py`는 `MUJOCO_GL=egl`을 강제 설정하므로 EGL 헤드리스 렌더링을 지원하는 Linux/Colab GPU 런타임에서만 동작하며, 로컬 Windows 환경에서는 렌더링 단계가 실패할 수 있다. 3D 영상 재생은 Colab에서 수행한다.

## 6. Experimental results (V4–V10 pipeline)

아래 수치는 저장된 실험 CSV와 결과 요약을 기준으로 한다. 서로 다른 실험의 성공률을 합산하지 않는다.

| Version | 목적 | 실행 방식 | 평가 규모 |
|---|---|---|---:|
| V4 | 정적 환경, 의미 제약 | MuJoCo | 32개 조건 × 5개 정책 = 160 |
| V8 | 주행 중 환경 변화 | MuJoCo | 8개 조건 × 4개 정책 = 32 |
| V9 | 언어 조건 및 미학습 명령 조합 | 합성 경로 선택 평가 | 800 |
| V10 | 언어 조건, Diffusion, 주행 통합 | MuJoCo | 10개 환경 × 4개 명령 × 4개 정책 = 160 |

MuJoCo 총 352회, 별도 V9 모델 평가 800회. 반복 무작위 시험이나 통계적 우위 검증을 의미하지 않는다.

### V4 — 정적 환경 안전 도착률

| 정책 | 기하 환경 (n=16) | 의미 제약 환경 (n=16) |
|---|---:|---:|
| Planner + Memory | 75% | 25% |
| Semantic Planner | 75% | 75% |
| VLA + Memory | 50% | 68.75% |
| VLA Retry | 50% | 75% |
| Hybrid | 75% | 75% |

[상세 CSV](v4_benchmark.csv), [요약](v4_summary.json). Hybrid는 통행 가능한 조건 24/24에서 안전 도착했다. 통행 불가능 조건에서의 안전 정지는 도착과 별도로 평가했다.

### V8 — 동적 환경 안전 도착률

| 정책 | 안전 도착 (n=8) | 금지구역 진입 |
|---|---:|---:|
| Geometry Replanner | 4/8 (50%) | 4 |
| Semantic Replanner | 6/8 (75%) | 0 |
| VLA Retry | 5/8 (62.5%) | 0 |
| Hybrid | 6/8 (75%) | 0 |

[상세 CSV](v8_dynamic_benchmark.csv), [이벤트 로그](v8_events.json), [요약](v8_summary.json). 안전 대기와 통로 재개방 후 재출발을 확인했다.

### V9 — 언어 조건 및 명령 조합

2,400개 합성 학습 샘플, 35 epoch. 25개 테스트 특징 집합 × 2개 표시 배치 × 4개 명령 × 4개 정책 = 800회 평가. Geometry의 지시 준수율 76%, Semantic/VLA/Hybrid는 각각 100%. 혼잡 회피와 공사 회피의 미학습 조합도 제한된 조건 표현에서 수행했다. 일반 자연어 이해나 물리 주행 평가가 아니다. [상세 CSV](v9_benchmark.csv), [학습 기록](v9_training.csv), [요약](v9_summary.csv).

### V10 — 최종 통합 검증

| 정책 | 안전 도착 | 지시 준수 안전 도착 | 평균 행동 계산 시간 |
|---|---:|---:|---:|
| Geometry | 40/40 | 26/40 (65%) | 0.36 ms |
| Semantic | 40/40 | 40/40 (100%) | 0.27 ms |
| VLA + Diffusion | 40/40 | 40/40 (100%) | 39.58 ms |
| Hybrid | 40/40 | 40/40 (100%) | 37.61 ms |

Hybrid: 미학습 복합 조건 10/10, 새 장애물 환경 16/16, Diffusion 후보 832개, 채택 경로 52개(재계획 포함), fallback 0회, 재계획 12회. [Benchmark](benchmark.csv), [정책 요약](summary.csv), [조건별 결과](by_condition.csv), [이벤트 로그](events.json).

**평가 기준:** 지시 준수 안전 도착은 목적지 도착, 안전 조건 및 당시 이용 가능한 통로 중 정의된 비용 기준을 만족하는 것이다. 비용은 양자화된 전문가 경로 길이와 요청된 혼잡/공사 비용의 합이다. 회피는 절대 금지가 아닌 우선순위이며, 양쪽 조건을 동시에 피할 수 없는 경우 합산 비용을 최소화한다. Geometry는 선택적 의미 비용을 제외하고 다른 세 정책은 동일 의미 정보를 사용한다.

**결론:** 기존 기하 Planner 대비 지시 준수 안전 도착률이 65%에서 100%로 높아졌으나 Semantic Planner도 100%를 달성했다. VLA의 독립적 성능 우위, Hybrid fallback 효과 및 기억의 독립적 개선 효과는 입증하지 못했다. 통합 구조의 작동 가능성과 제한된 명령 조합의 행동 연결을 확인했다.

## 7. Final 3D demos (V10 pipeline)

아래 영상은 V10 Colab MuJoCo 실행 상태를 재생한 합성 시뮬레이션이다. 실제 실외 로봇 촬영 영상이 아니다. HUD 보강 이전의 최종 영상을 사용한다.

| Demo | Video |
|---|---|
| 동일 환경, 다른 언어 지시 | [MP4](command_comparison_3d.mp4) |
| 새로운 장애물 형태 | [MP4](unseen_geometry_comparison_3d.mp4) |
| 통로 차단, 안전 대기, 재개방 및 재출발 | [MP4](dynamic_comparison_3d.mp4) |

![동일 환경 명령 비교](command_comparison_3d.png)

## 8. Limitations & future SWM strategy

- 입력은 합성 지도와 제한된 어휘 조건이며 실제 카메라 기반 범용 VLA가 아니다. L/T 장애물은 보수적인 사각 외곽 정보를 사용했다.
- 통로 차단은 스크립트 이벤트이며 실제 센서 감지 검증이 아니다. 주행은 평면 모델이고 바퀴 접지 동역학이나 실제 보행자 상호작용 검증이 아니다.
- SWM 공개 보행 공간 프레임을 Qwen-VL로 분석했으나 좌우 통로 분류는 unknown이었고 자동 물리 환경 매핑은 중단했다. SWM 데이터는 자체 모델 학습에 사용하지 않았다.
- 향후 SWM 기반 시각 데이터 확장, 희귀 상황 합성, 신규 지역 사전 학습 및 시각적 Sim-to-Real 개선을 검토한다. 로봇 행동에 따른 미래 상태 예측은 별도의 행동 조건부 모델 개발이 필요하다.
- 서울에서 부산, 도쿄, 뉴욕으로 확장하는 사업 가설: 현지 데이터 확보 → SWM 방식의 시각 데이터 확장 → 품질 검증 및 라벨링 → 실제/시뮬레이션 행동 데이터 정렬 → VLA 학습 → MuJoCo 및 현장 검증. SWM이 해당 도시를 이미 지원하거나 비용 절감이 실증됐다는 뜻은 아니다.
- 검증 계획: 기존 데이터만 사용한 모델과 SWM 시각 데이터를 추가한 모델을 동일 미학습 실제 보행로에서 비교한다. 인식 정확도, 안전 성공률, 원격 개입률, 데이터 수집량, 신규 지역 검증 기간을 측정한다.

## 9. Repository guide

저장소 최상위에 아래 파일이 있다.

- **핵심 실험(3절)**: [scenario_experiment.py](scenario_experiment.py), [scenario_sweep.py](scenario_sweep.py), [render_scenarios.py](render_scenarios.py), [video_state_replay.py](video_state_replay.py), [결과/영상](scenario_results/)
- [V10 Colab 노트북](V10_Colab.ipynb)
- [V10 Python 소스](v10.py), [3D 렌더러](render_v10.py), [통로 선택 가중치](route_weights.pt), [Diffusion 가중치](vla.pt)
- [V4 결과](v4_benchmark.csv), [V8 결과](v8_dynamic_benchmark.csv), [V9 결과](v9_benchmark.csv)
- [V10 결과](benchmark.csv), [상태 기록](states.npz), 3D 데모 영상 3개(7절)
- [외부 기술 및 이용 조건](THIRD_PARTY_NOTICES.md)


## 10. References & license

- [Hackathon guide](https://alohays.github.io/paper2pr/slides/lectures/assist-2026f-hackathon.html)
- [Seoul World Model project](https://seoul-world-model.github.io/), [official repository](https://github.com/naver-ai/seoul-world-model)
- [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- [MuJoCo](https://github.com/google-deepmind/mujoco), [PyTorch](https://pytorch.org/), [Google Colab](https://colab.research.google.com/)
- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)

외부 SWM 영상/체크포인트 및 Qwen 모델 가중치는 이 업로드 패키지에 포함하지 않았다. 프로젝트 자체 코드의 공개 라이선스는 팀 합의 후 결정해야 하며 이 README만으로 재사용 권한을 부여하지 않는다. 공개 전 팀원 이름 게시 동의와 제3자 권리 및 라이선스를 확인한다. 상세 내용은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고한다.
