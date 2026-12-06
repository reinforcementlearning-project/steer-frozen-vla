# Frozen SmolVLA + DSRL-SAC: Test 결과

- 작성: 2026-11-29, 서버 `summit2`, 저장소 `~/steer-frozen-vla`, 브랜치 `dsrl/noise-sac`
- 범위: DSRL-SAC 9개 정책의 test(9개 조건 × 50 에피소드), Frozen Base 및 Residual-SAC와의 비교, 교란 후 개입 제거(2026-12-05 추가).
- 앞 문서: [`dsrl-validation.md`](dsrl-validation.md) (학습, checkpoint 선정, 공통 SAC 설정 문제)
- 원본 결과: `results/dsrl_test/` (서버, git 미추적, 약 30MB). 요약 사본: [`docs/evidence/dsrl_test/`](evidence/dsrl_test/)
- 표기: **측정**은 평가 보고서에서 직접 계산한 값이고, **추정**은 측정에 근거한 해석이다(인과 미확정).
- 통계: Residual의 `configs/robustness_protocol.json`을 그대로 적용했다(§1.3).

## 0. 결론 요약

1. **평가 파이프라인은 Residual 평가와 일치한다 (측정).** Frozen Base 450 에피소드 전부에서 초기 상태, 성공 여부, 에피소드 길이, 교란 시점이 Residual 평가의 Base와 같다(§2).
2. **선정 checkpoint는 4cm에서만 Base보다 높고, 보정 후에는 유의하지 않다 (측정).**
   - 0cm(M1): −4.0 ~ +2.0%p. 2cm(M2): 0.0 ~ +2.5%p. 모두 p > 0.5.
   - 4cm(M3): seed 42 +11.0%p(p = 0.009, Holm 0.071), seed 44 +11.5%p(p = 0.006, Holm 0.056), seed 43 +5.5%p(2k) 또는 +3.5%p(13k), 둘 다 유의하지 않다.
   - 9개 주 검정 중 Holm 보정 후 0.05 아래인 것은 없다.
3. **seed 43에서는 학습 효과의 증거가 없다 (측정).** 규칙대로 선정된 2k checkpoint는 SAC 업데이트가 0번이다. 13k 대안도 Base, Gaussian latent와 구분되지 않는다.
4. **학습하지 않은 Gaussian latent는 Base와 같다 (측정).** M3 +2.0%p(p = 0.69). seed 42/44의 4cm 이득은 noise를 바꾸기만 해서 생기는 것이 아니다(Gaussian 대비 +9.0, +9.5%p, 탐색).
5. **Residual-SAC와는 구분되지 않는다 (측정).** 선정 checkpoint끼리의 paired 차이는 M2 −3.0 ~ −1.5%p, M3 −2.5 ~ +6.5%p이고 9개 검정 모두 Holm p ≥ 0.58이다.
6. **최종 20k checkpoint는 Base보다 나쁘다 (측정).** M1 −10 ~ −16%p, M2 −10 ~ −19%p, M3 −6 ~ −9.5%p. Residual 최종 checkpoint보다도 8 ~ 16%p 낮다. 세 seed 모두 +x 방향이 무너지고 −x 4cm만 오른다(§5).
7. **4cm 이득이 교란 후의 latent에서 나오는지는 seed마다 다르다 (측정, 탐색).** 교란 후 latent를 Base noise로 되돌리면 seed 42는 이득이 사라지고(58.0 → 49.5%, p = 0.014), seed 44는 이득이 남는다(58.5 → 56.5%, Base 대비 +9.5%p). 일관된 "적응"의 근거는 없다(§3.7).

## 1. 설정

### 1.1 Test 계획 (test 전에 기록)

- [`test_plan.json`](evidence/dsrl_validation/queue/test_plan.json): 2026-11-28 22:34 작성. 첫 test 에피소드는 23:05 이후에 시작됐다.
- 조건: `primary`(0cm, ±x/±y 2cm), `distance_4cm`(±x/±y 4cm). 조건마다 50 에피소드, eval seed 0, 결정론적 행동(actor 평균), 교란 후에도 정책이 latent를 고른다.
- 에피소드 i는 모든 정책에서 reset/noise seed i와 init state i를 같게 쓴다.
- 81개 작업(정책 9 × 조건 9)을 GPU가 빌 때 자동으로 시작하는 방식으로 돌렸다. 2026-11-28 23:13 ~ 11-29 01:25에 전부 끝났고, 실패나 포기한 작업은 없다.

### 1.2 정책

| 이름 | 내용 |
|---|---|
| `base` | Frozen SmolVLA (에피소드 seed의 Gaussian 초기 noise) |
| `gaussian` | 학습 없는 기준: 결정마다 무작위 Gaussian latent(±2.5 clip) |
| `s42_val` | seed 42 validation 선정, `ckpt_00001500` (15k) |
| `s43_val_rule` | seed 43 규칙 그대로 선정, `ckpt_00000200` (2k, SAC 업데이트 0번) |
| `s43_val_trained` | seed 43에서 업데이트 0번 후보를 뺀 선정, `ckpt_00001300` (13k) |
| `s44_val` | seed 44 validation 선정, `ckpt_00000700` (7k) |
| `s42_final`, `s43_final`, `s44_final` | `ckpt_00002000` (약 19.7k control step), 보조 |

### 1.3 통계 (Residual 프로토콜을 그대로 적용)

- 주 지표: M1(0cm), M2(2cm 4방향 균등 평균), M3(4cm 4방향 균등 평균)의 Base 대비 차이.
- 주 검정: seed 3 × 지표 3 = 9개. 에피소드별 차이에 대한 paired sign-flip permutation test(200,000회), 9개에 Holm 보정, 95% paired bootstrap CI(10,000회).
- 탐색(보정 없음, 주장 근거로 쓰지 않음): Gaussian 및 최종 checkpoint 비교, 조건별 exact McNemar.
- **주의:** DSRL test 전에 고정한 것은 정책 목록과 조건(§1.1)뿐이다. 검정 방법은 DSRL용으로 따로 등록하지 않았고, test 후에 Residual의 것을 변경 없이 적용했다.
- **seed 43:** 공식 checkpoint가 정해지기 전에 두 후보를 모두 평가했다. 아래 표는 두 경우를 모두 싣는다. seed 43을 어느 쪽으로 두어도 9개 검정의 Holm 결과는 같다.

## 2. 평가 검증

### 2.1 Residual 평가의 Base와 대조 (측정, `R_base_cross_check.csv`)

- 대상: 이 평가의 `base`와 Residual 평가(`results/residual_robustness/evals/base_*.json`)의 Base, 9개 조건 × 50 에피소드.
- 450 에피소드 전부에서 초기 상태 hash, 성공 여부, 에피소드 길이, 교란 step이 같다.
- 따라서 두 평가의 에피소드는 같은 것이고, DSRL과 Residual을 에피소드 단위로 짝지어 비교할 수 있다(§4).

### 2.2 교란 적용 (측정, `T_perturbation_check.csv`)

- 9개 정책 모두 450/450 에피소드에서 교란이 적용됐다. 이동량 오차는 1e-16 m 이하다.
- 교란 step 평균은 정책별 32.9 ~ 34.7(Base 33.5), 범위 26 ~ 39다.

## 3. 강건성 (280 step)

### 3.1 조건별 성공 수 (측정, 50 에피소드 중, `T_success_by_condition.csv`)

| 정책 | 0cm | +x 2cm | −x 2cm | +y 2cm | −y 2cm | +x 4cm | −x 4cm | +y 4cm | −y 4cm |
|---|---|---|---|---|---|---|---|---|---|
| Frozen Base | 47 | 41 | 46 | 34 | 41 | 15 | 33 | 12 | 34 |
| Gaussian latent | 45 | 38 | 43 | 36 | 45 | 14 | 36 | 15 | 33 |
| s42_val (15k) | 48 | 40 | 45 | 38 | 44 | 20 | 40 | 24 | 32 |
| s43_val_rule (2k) | 45 | 42 | 45 | 35 | 40 | 18 | 36 | 18 | 33 |
| s43_val_trained (13k) | 46 | 43 | 43 | 36 | 41 | 17 | 34 | 20 | 30 |
| s44_val (7k) | 45 | 41 | 44 | 44 | 36 | 28 | 35 | 27 | 27 |
| s42_final (20k) | 42 | 23 | 44 | 35 | 40 | 4 | 45 | 17 | 16 |
| s43_final (20k) | 41 | 29 | 38 | 27 | 38 | 7 | 40 | 11 | 22 |
| s44_final (20k) | 39 | 19 | 41 | 27 | 37 | 3 | 42 | 5 | 25 |

### 3.2 주 지표 (측정, 9개 검정, `T_primary_metrics.csv`)

Base는 M1 94.0%, M2 81.0%, M3 47.0%다.

| Seed | 지표 | 정책 | 차이 (%p) | 95% bootstrap CI | sign-flip p | Holm p |
|---|---|---|---|---|---|---|
| 42 | M1 0cm | 96.0 | +2.0 | [−6.0, +10.0] | 1.0 | 1.0 |
| 42 | M2 2cm | 83.5 | +2.5 | [−3.5, +8.5] | 0.51 | 1.0 |
| 42 | M3 4cm | 58.0 | **+11.0** | [+3.5, +18.5] | 0.0089 | 0.071 |
| 43 (2k) | M1 0cm | 90.0 | −4.0 | [−16.0, +6.0] | 0.73 | 1.0 |
| 43 (2k) | M2 2cm | 81.0 | 0.0 | [−5.0, +5.0] | 1.0 | 1.0 |
| 43 (2k) | M3 4cm | 52.5 | +5.5 | [−1.0, +12.5] | 0.16 | 1.0 |
| 43 (13k) | M1 0cm | 92.0 | −2.0 | [−12.0, +8.0] | 1.0 | 1.0 |
| 43 (13k) | M2 2cm | 81.5 | +0.5 | [−5.0, +5.5] | 1.0 | 1.0 |
| 43 (13k) | M3 4cm | 50.5 | +3.5 | [−4.0, +11.5] | 0.46 | 1.0 |
| 44 | M1 0cm | 90.0 | −4.0 | [−16.0, +6.0] | 0.73 | 1.0 |
| 44 | M2 2cm | 82.5 | +1.5 | [−3.5, +6.5] | 0.70 | 1.0 |
| 44 | M3 4cm | 58.5 | **+11.5** | [+4.0, +19.0] | 0.0062 | 0.056 |

- seed 43 행은 2k 또는 13k 중 하나만 9개 검정에 들어간다. 어느 쪽이든 seed 42, 44의 Holm p는 위와 같다.
- **측정:** M3의 방향은 세 seed 모두 양(+)이다. seed 42, 44는 bootstrap CI가 0을 포함하지 않지만, Holm 보정 후 p는 0.05보다 크다.
- **측정:** M1은 seed 43, 44에서 −4.0%p(2 에피소드)다. 유의하지 않지만, Residual의 선정 checkpoint(0 ~ +2.0%p)와 달리 음(−)의 방향이다.

### 3.3 학습하지 않은 기준 (탐색, `T_exploratory_metrics.csv`)

- `gaussian` vs Base: M1 −4.0%p(p = 0.69), M2 0.0%p(p = 1.0), M3 +2.0%p(p = 0.69).
- 선정 checkpoint vs `gaussian`의 M3: s42 +9.0%p(p = 0.019), s44 +9.5%p(p = 0.015), s43 2k +3.5%p(p = 0.38), s43 13k +1.5%p(p = 0.77). 보정하지 않은 값이다.
- **측정:** 무작위 latent만으로는 4cm 성공률이 오르지 않는다. seed 42, 44의 이득은 학습된 latent에서 나온다.

### 3.4 방향별 (탐색, 보정 없음, `T_mcnemar_by_condition.csv`)

- 선정 checkpoint의 이득은 Base가 약한 +x 4cm(15 → 17 ~ 28)와 +y 4cm(12 → 18 ~ 27)에 몰려 있다.
  - s42_val +y 4cm: 16득/4실(p = 0.012).
  - s44_val +x 4cm: 15득/2실(p = 0.002), +y 4cm: 17득/2실(p < 0.001), +y 2cm: 10득/0실(p = 0.002).
- Base보다 낮아진 방향도 있다. s44_val은 −y 4cm에서 2득/9실(p = 0.065), −y 2cm에서 41 → 36이다.
- **측정:** s44_val은 +y 쪽이 오르고 −y 쪽이 내려간다. 모든 방향이 고르게 좋아진 것이 아니다.
- Residual 문서 §3.4도 이득이 +y 4cm, +x 4cm에 몰린다고 보고했다. 같은 방향들이다.

### 3.5 시간 제한 (측정, `T_success_by_horizon.csv`, `T_episode_difficulty.csv`)

- 실패는 9개 정책 모두 280 step 시간 초과뿐이다(조기 종료 실패 0건).
- 4cm 누적 성공 수(200 에피소드 중):

  | 정책 | ≤160 | ≤200 | ≤240 | ≤280 |
  |---|---|---|---|---|
  | Base | 29 | 64 | 88 | 94 |
  | s42_val | 34 | 75 | 102 | 116 |
  | s44_val | 31 | 81 | 107 | 117 |
  | s43_val_rule | 29 | 73 | 94 | 105 |
  | s43_val_trained | 25 | 60 | 93 | 101 |

- **측정:** s42_val, s44_val의 Base 대비 차이는 200 step에서 이미 +11, +17이고 280 step에서 +22, +23이다. 240 ~ 280 step 구간에서도 성공이 계속 늘어난다(Base +6, s42_val +14, s44_val +10).
- 9개 정책이 모두 실패한 에피소드는 +x 4cm 18개, +y 4cm 15개, −y 4cm 5개, +y 2cm 5개다. 이 조건들의 성공률 상한은 280 step 안에서 낮다.

### 3.6 Validation 점수와 test의 관계 (측정)

같은 ±x/±y 2cm 조건에서 선정 checkpoint의 validation 점수(40 에피소드, eval seed 1000)와 test M2(200 에피소드, eval seed 0)를 나란히 놓았다. 괄호는 같은 에피소드에서의 Base 대비 차이다.

| Seed | Validation (Base 77.5%) | Test M2 (Base 81.0%) |
|---|---|---|
| 42 (15k) | 90.0% (+12.5%p) | 83.5% (+2.5%p) |
| 43 (2k) | 85.0% (+7.5%p) | 81.0% (0.0%p) |
| 43 (13k) | 82.5% (+5.0%p) | 81.5% (+0.5%p) |
| 44 (7k) | 87.5% (+10.0%p) | 82.5% (+1.5%p) |

- **측정:** Validation에서의 Base 대비 +5.0 ~ +12.5%p는 test에서 0.0 ~ +2.5%p로 줄었다.
- **추정:** 후보 19개 중 40 에피소드 점수가 가장 높은 것을 고르면, 우연히 높게 나온 점수가 뽑힌다(선정 편향). Validation 점수는 checkpoint 선정에만 쓰고 성능 추정치로 쓰지 않는다.
- 선정에는 2cm validation 결과만 썼고 4cm 결과는 쓰지 않았다. 따라서 M3에는 이 선정 편향이 직접 들어가지 않는다.

### 3.7 교란 후 개입 제거 (탐색, 보정 없음, `A_postperturb_ablation.csv`)

- 계획: [`queue/ablation_plan.json`](evidence/dsrl_test/queue/ablation_plan.json). 2026-12-05 20:04 작성, 첫 에피소드는 20:44에 시작됐다. §3.2의 주 검정에 포함되지 않는다.
- 방법: 선정 checkpoint를 `--post-perturb base`로 다시 평가했다(postoff). 물체가 옮겨진 뒤 첫 결정부터 정책 latent 대신 Frozen Base의 noise를 쓴다. 교란 조건 8개 × 50 에피소드, eval seed 0.
- 검증(측정, `A_postperturb_sanity.csv`): 정책마다 400 에피소드 전부에서 초기 상태, 교란 step, 교란 전 latent가 full run과 같다. postoff에서 정책이 latent를 고른 결정은 에피소드당 평균 3.9개(전체 약 20.5개 중)다.

| 정책 | 거리 | full | postoff | Base | full − postoff | full만 성공 / postoff만 성공 | McNemar p | postoff − Base (p) |
|---|---|---|---|---|---|---|---|---|
| s42_val | 2cm | 83.5 | 81.5 | 81.0 | +2.0 | 14 / 10 | 0.54 | +0.5 (1.0) |
| s42_val | 4cm | 58.0 | 49.5 | 47.0 | **+8.5** | 30 / 13 | 0.014 | +2.5 (0.51) |
| s43_val_rule | 2cm | 81.0 | 82.5 | 81.0 | −1.5 | 10 / 13 | 0.68 | +1.5 (0.66) |
| s43_val_rule | 4cm | 52.5 | 50.5 | 47.0 | +2.0 | 19 / 15 | 0.61 | +3.5 (0.34) |
| s43_val_trained | 2cm | 81.5 | 81.0 | 81.0 | +0.5 | 10 / 9 | 1.0 | 0.0 (1.0) |
| s43_val_trained | 4cm | 50.5 | 53.0 | 47.0 | −2.5 | 18 / 23 | 0.53 | +6.0 (0.065) |
| s44_val | 2cm | 82.5 | 81.5 | 81.0 | +1.0 | 22 / 20 | 0.88 | +0.5 (1.0) |
| s44_val | 4cm | 58.5 | 56.5 | 47.0 | +2.0 | 22 / 18 | 0.64 | **+9.5** (0.013) |

- **측정 (seed 42):** 교란 후 latent를 끄면 4cm 성공률이 Base 수준으로 돌아간다(49.5%, Base 대비 +2.5%p). 방향별로는 +x 4cm 20 → 13, +y 4cm 24 → 18, −x 4cm 40 → 36, −y 4cm 32 → 32다. seed 42의 4cm 이득은 교란 이후의 latent가 있어야 생긴다.
- **측정 (seed 44):** 교란 후 latent를 꺼도 4cm 성공률이 거의 그대로이고(56.5%), Base 대비 이득(+9.5%p)이 남는다. seed 44의 4cm 이득은 교란 이전 약 4개 결정의 latent에서 나온다.
- **측정 (seed 43):** 두 후보 모두 full과 postoff가 구분되지 않는다.
- **측정 (2cm):** 어느 정책도 full, postoff, Base가 구분되지 않는다.
- p는 보정하지 않은 값이다. 8개 비교에 Bonferroni를 적용하면 seed 42의 0.014도 0.05를 넘는다.
- **해석의 한계:** seed 42의 결과는 "교란 이후에도 latent가 필요하다"는 것까지만 보여 준다. 그 latent가 교란 방향에 맞춰 달라지는지(반응)인지, 교란과 무관하게 같은 보정을 계속 넣는 것인지는 이 실험으로 구분할 수 없다(Residual 문서 §4.2의 C2 분기 분석이 필요하다).
- Residual의 같은 실험(Residual 문서 §4.4)은 seed 42, 43에서 이득이 남고 seed 44에서 Base 수준으로 돌아갔다. 두 방법 모두 seed에 따라 결과가 갈리며, 어느 쪽에서도 일관된 사후 보정의 근거는 없다.
- **결론:** "교란에 적응한다"는 표현은 쓰지 않는다.

## 4. Residual-SAC와의 비교 (측정, `R_dsrl_minus_residual.csv`)

같은 seed의 선정 checkpoint끼리 에피소드별로 짝지었다(DSRL − Residual). Residual의 선정 checkpoint는 12k, 7k, 6k다.

| Seed | 지표 | Residual | DSRL | 차이 (%p) | 95% bootstrap CI | sign-flip p | Holm p |
|---|---|---|---|---|---|---|---|
| 42 | M1 | 96.0 | 96.0 | 0.0 | [0.0, 0.0] | 1.0 | 1.0 |
| 42 | M2 | 85.5 | 83.5 | −2.0 | [−8.5, +4.5] | 0.65 | 1.0 |
| 42 | M3 | 56.5 | 58.0 | +1.5 | [−5.0, +8.5] | 0.78 | 1.0 |
| 43 (2k) | M1 | 94.0 | 90.0 | −4.0 | [−10.0, 0.0] | 0.50 | 1.0 |
| 43 (2k) | M2 | 84.0 | 81.0 | −3.0 | [−8.5, +2.5] | 0.38 | 1.0 |
| 43 (2k) | M3 | 53.0 | 52.5 | −0.5 | [−7.0, +6.0] | 1.0 | 1.0 |
| 43 (13k) | M1 | 94.0 | 92.0 | −2.0 | [−8.0, +4.0] | 1.0 | 1.0 |
| 43 (13k) | M2 | 84.0 | 81.5 | −2.5 | [−8.5, +3.5] | 0.51 | 1.0 |
| 43 (13k) | M3 | 53.0 | 50.5 | −2.5 | [−9.5, +4.5] | 0.59 | 1.0 |
| 44 | M1 | 94.0 | 90.0 | −4.0 | [−16.0, +6.0] | 0.73 | 1.0 |
| 44 | M2 | 84.0 | 82.5 | −1.5 | [−6.5, +3.5] | 0.70 | 1.0 |
| 44 | M3 | 52.0 | 58.5 | +6.5 | [+0.5, +12.5] | 0.065 | 0.58 |

- **측정:** 9개 검정 모두 Holm p ≥ 0.58이다. M2는 세 seed 모두 DSRL이 1.5 ~ 3.0%p 낮고, M3는 seed에 따라 −2.5 ~ +6.5%p다.
- Residual 문서 §7.3의 기준(차이가 5%p 이하면 "차이 없음"이 아니라 "구분 불가")에 따르면 두 방법은 **구분 불가**다.
- seed 42에는 Residual 문서 §1.4의 독립성 주의가 Residual 쪽에 붙는다. DSRL의 설정(latent 6차원, ±2.5, 결정당 업데이트 10번)은 test 결과를 보고 고른 것이 아니다.
- 학습 설정의 차이: DSRL은 결정(10 step chunk)당 한 번 행동하고 결정당 10번 업데이트한다. Residual은 control step마다 행동하고 step당 1번 업데이트한다. 20,000 control step 동안 업데이트 횟수는 DSRL 약 1.8만 번, Residual 약 1.9만 번이다.

## 5. 최종 20k checkpoint (탐색)

| 정책 | M1 | M2 | M3 | Base 대비 M1 / M2 / M3 (%p) | Residual 최종 대비 M1 / M2 / M3 (%p) |
|---|---|---|---|---|---|
| s42_final | 84.0 | 71.0 | 41.0 | −10.0 / −10.0 / −6.0 | −10.0 / −11.0 / −13.0 |
| s43_final | 82.0 | 66.0 | 40.0 | −12.0 / −15.0 / −7.0 | −10.0 / −10.5 / −8.0 |
| s44_final | 78.0 | 62.0 | 37.5 | −16.0 / −19.0 / −9.5 | −12.0 / −16.0 / −12.5 |

- **측정:** Base 대비 M2는 세 seed 모두 p < 0.01이다(Holm 0.057, 0.003, < 0.001, 9개 검정 기준).
- **측정:** Residual 최종 checkpoint는 Base 대비 M2 −4.5 ~ +1.0%p, M3 +1.0 ~ +7.0%p였다(Residual 문서 §3.3). DSRL의 후반 하락이 훨씬 크다.
- **측정 (방향 편향):** 세 seed 모두 같은 모양이다.
  - +x 2cm: 41 → 23, 29, 19. +x 4cm: 15 → 4, 7, 3.
  - −x 4cm: 33 → 45, 40, 42(Base보다 높다).
  - −y 4cm: 34 → 16, 22, 25.
- **측정 (latent, `T_latent_summary.csv`):** 최종 checkpoint의 latent 평균 norm은 2.28 ~ 2.57로 학습된 선정 checkpoint(1.68 ~ 1.86)보다 크다(업데이트 0번인 2k는 0.48). 첫 번째 차원 평균이 세 seed 모두 음수(−0.63, −0.35, −0.80)이고 다섯 번째 차원 평균이 양수(+0.94, +1.19, +0.36)다.
- **추정:** 최종 정책은 한쪽으로 치우친 큰 offset을 내고, 그 offset이 −x 교란에는 맞고 +x 교란과 무교란에는 해롭다. offset이 상태에 따라 얼마나 변하는지는 분석하지 않았다. Validation에서 본 후반 하락(`dsrl-validation.md` §4.3, §4.6)과 같은 현상이다.
- **추정:** 원인이 공통 SAC 설정(`dsrl-validation.md` §5)인지는 설정을 고쳐 다시 학습하기 전까지 확정할 수 없다.

## 6. 합의가 필요한 사항 (갱신)

1. **seed 43의 공식 checkpoint.** 두 후보의 test 숫자가 이미 나왔으므로 지금 고르면 사후 선택이다. 규칙을 바꾸지 않은 `ckpt_00000200`(2k)을 공식으로 두고 13k를 민감도 분석으로 싣는 것을 제안한다. 어느 쪽이든 결론(§0의 2, 3, 5)은 같다.
2. **공통 SAC 설정을 고칠지** (`dsrl-validation.md` §6의 2). §5의 결과로 DSRL 쪽 필요성이 더 커졌다.
3. **추가 실험의 범위**(§7).

## 7. 하지 않은 것

- **400 step 진단**: §3.5에서 240 ~ 280 step에도 성공이 늘고 있으므로, Residual 문서 §5.3처럼 ±y 4cm는 시간 제한에 잘렸을 가능성이 있다.
- **C2 분기 분석**(교란 방향별 latent 반응, §3.7의 해석에 필요), timing 및 chunk phase 보조 세트.
- **설정을 고친 재학습**(확인 실험).

## 8. 한계

- 조건당 50 에피소드다. M2, M3의 95% CI 반폭은 약 ±5 ~ 7.5%p다.
- seed 3개로는 seed 수준의 검정을 할 수 없다. 방향 일관성과 범위만 서술했다.
- 검정 방법은 test 후에 Residual의 것을 가져와 적용했다(§1.3).
- seed 43은 두 후보를 모두 평가했다(§6).
- Task 하나, 교란 시점 하나(18cm 진입), 방향 4개, 거리 2개에 대한 결과다. 4cm는 학습 분포(2cm) 밖이다.
- 하이퍼파라미터 탐색은 하지 않았다.

## 9. 파일 및 재현

### 9.1 코드 (이 브랜치)

- `scripts/eval_dsrl.py`: 평가.
- `scripts/analyze_dsrl_test.py`: 이 문서의 표.
- `scripts/smoke_dsrl.sh`: DSRL smoke test(단위 테스트, 짧은 학습, 평가, 기록된 test 결과 재현 확인).
- [`evidence/dsrl_validation/queue/run_test.sh`](evidence/dsrl_validation/queue/run_test.sh), `jobs.txt`, `test_plan.json`: 대기열 실행 스크립트와 계획.

### 9.2 증거 (`docs/evidence/dsrl_test/`)

- `T_success_by_condition.csv`, `T_primary_metrics.csv`, `T_exploratory_metrics.csv`, `T_mcnemar_by_condition.csv`
- `T_perturbation_check.csv`, `T_success_by_horizon.csv`, `T_episode_difficulty.csv`, `T_latent_summary.csv`
- `T_episodes.csv`: 에피소드별 요약 4,050행(성공, 길이, 교란 step, latent norm, 초기 상태 hash 앞 12자). 원본 보고서(약 30MB, 결정별 latent 포함)는 서버의 `results/dsrl_test/`에만 있다.
- `R_base_cross_check.csv`, `R_dsrl_minus_residual.csv`, `R_residual_successes.csv`: Residual 평가 보고서를 읽어 만든 표.
- `A_postperturb_ablation.csv`, `A_postperturb_by_condition.csv`, `A_postperturb_sanity.csv`: 교란 후 개입 제거(§3.7). 계획과 실행 스크립트는 `queue/`에 있다.

### 9.3 재현 명령 (서버, 저장소 루트)

```bash
source scripts/server_env.sh <gpu>

# 정책 하나 x 조건 하나
"$PY" -B scripts/eval_dsrl.py --policy results/dsrl_train_v1_s42/checkpoints/ckpt_00001500.pt \
  --set distance_4cm --condition=+y4 --out results/dsrl_test/s42_val/distance_4cm_py4.json

# 분석 (CPU). --residual-evals 는 Residual 평가 보고서 디렉터리
CUDA_VISIBLE_DEVICES="" "$PY" -B scripts/analyze_dsrl_test.py \
  --residual-evals <residual worktree>/results/residual_robustness/evals
```
