# steer-frozen-vla — Dynamic LIBERO × Frozen SmolVLA RL

**Learning to Correct a Frozen VLA under Dynamic Object Perturbations: Action-Space Residual RL vs. Flow-Noise RL**

동적 물체 교란이 있는 LIBERO 환경에서, 가중치를 고정한 SmolVLA의 행동을 소형 SAC 정책으로 보정한다. 보정 위치가 다른 두 방법을 같은 환경, 같은 SAC 코드, 같은 평가 프로토콜로 비교한다.

- **Residual-SAC** (이승연): VLA action에 잔차를 더한다. `a_exec = clip(a_base + 0.1·tanh(Δa))`. 6D 팔 보정이고 그리퍼는 보정하지 않는다. 매 control step마다 행동한다.
- **DSRL-SAC** (이다혜): RL 정책이 flow-matching 초기 noise latent를 고른다. `a_exec = SmolVLA(obs, f(z))`. VLA chunk(10 step)마다 한 번 행동한다.

## 제출 자료와 검토 방법

- **보고서:** [Team ainstein 프로젝트 보고서 (공개용 슬라이드 PDF)](docs/ainstein-project-report.pdf).
- **결과 확인(GPU 불필요):** [Residual-SAC 결과 CSV](docs/evidence/residual_robustness/R_primary_metrics.csv), [DSRL-SAC 결과 CSV](docs/evidence/dsrl_test/T_primary_metrics.csv), [두 방법의 paired 비교 CSV](docs/evidence/dsrl_test/R_dsrl_minus_residual.csv).
- **실행 재현:** §4의 전체 학습·평가는 CUDA GPU와 기존 summit2 환경을 전제로 한다. requirements.txt는 공통 SAC 및 테스트 의존성 목록이며 전체 시뮬레이터 설치를 대신하지 않는다. 다른 환경에서는 §10의 패키지 버전과 [LIBERO 경로 설정](docs/day1-runbook.md)을 참고한다. Residual 회귀 테스트에는 서버 절대경로로 지정된 체크포인트와 기존 평가 기록이 필요하다. DSRL은 학습된 s42 체크포인트가 없으면 해당 회귀 단계만 건너뛴다. [통합 PR #2](https://github.com/reinforcementlearning-project/steer-frozen-vla/pull/2)에 서버 검증 기록이 있다.
- **모델:** [Frozen SmolVLA 공개 체크포인트](https://huggingface.co/lerobot/smolvla_libero)는 [다운로드 스크립트](scripts/prepare_smolvla.py)로 revision을 고정해 받는다. 학습된 Residual-SAC의 공식 평가 체크포인트는 [GitHub Release](https://github.com/reinforcementlearning-project/steer-frozen-vla/releases/tag/residual-checkpoints-v1)에서 받을 수 있다(§4). 학습된 DSRL-SAC 체크포인트는 [GitHub Release](https://github.com/reinforcementlearning-project/steer-frozen-vla/releases/tag/dsrl-checkpoints-v1)에서 다운로드할 수 있다.

## 1. 결론 요약

- **세 학습 seed 평균에서 Frozen Base 대비 4cm 성공률은 Residual-SAC +6.8%p, DSRL-SAC +9.3%p였다.** 2cm에서는 각각 +3.5%p, +1.3%p였다. 이 표본만으로 방법의 우열이나 안정적인 개선을 결론 내리기 어렵다. 아래 §2.1에 seed 수준 요약과 보조 paired 검정을 함께 보고한다.
  - Base 대비 주 검정은 방법마다 9개(seed 3 × 지표 3)이며 Holm 보정을 했다. Residual의 검정 프로토콜은 사전 등록했고, DSRL에는 test 후 같은 검정 방식을 적용했다.
  - 이 중 0.05 미만은 Residual seed 42의 4cm 하나뿐이다(Holm p = 0.017). 그런데 seed 42는 test 결과를 본 뒤 설정을 골랐으므로 완전히 독립적인 검정이 아니다.
  - DSRL − Residual paired 검정 9개는 모두 Holm p ≥ 0.58이다.
- **선정 체크포인트의 평균 개선은 4cm에서 더 컸다.**
  - 2cm(학습 조건): +0~+4.5%p
  - 4cm(학습하지 않은 크기): +3.5~+11.5%p
  - 이득은 두 방법 모두 Frozen VLA가 약한 +x, +y 4cm 방향에 몰려 있다.
- **"교란에 대한 적응"은 확인되지 않았다.**
  - Residual: 교란 직후부터 residual을 꺼도 유의한 손실이 없다. 같은 교란 직전 상태에서 방향만 바꿨을 때 residual이 달라지는 정도도 작다. → 방향과 무관한 고정 보정이다.
  - DSRL: 교란 후 latent를 Base noise로 되돌리면 seed 42는 4cm 이득이 사라지고(58.0 → 49.5%, p = 0.014, 보정 없음), seed 44는 이득이 남는다(56.5%, Base 대비 +9.5%p). seed마다 결과가 갈려 일관된 사후 보정의 근거는 없다. 방향별 분기 검사는 하지 않았다.
- **학습을 끝까지(20k) 하면 오히려 나빠진다.** DSRL은 2cm에서 Base 대비 −10~−19%p다.
  - 공통 SAC 설정에서, 고정 entropy 보너스가 시간 초과 bootstrap을 통해 누적되는 문제가 원인 후보로 확인됐다. 재학습으로 확인하지는 않았다(§5).
- Residual의 작은 이득은 교란 시점을 Middle(10~15cm), Late(5~10cm)로 바꾸면 거의 사라진다.

결과를 읽을 때 전제:
- 공식 지표는 280 step, LIBERO 원본 init state, legacy 18cm 진입 교란 기준이다.
- **측정**은 평가 기록에서 계산한 값, **추정**은 그 해석이다.

## 2. 결과표

### 2.1 공식 평가 (280 step, 조건당 50 에피소드, eval seed 0, 모든 정책이 같은 에피소드)

- 성공률 단위는 %다.
  - M1: 0cm
  - M2: ±x/±y 2cm 균등 평균
  - M3: ±x/±y 4cm 균등 평균
- 정책은 seed별 validation 선정 checkpoint다. 선정 규칙(`configs/validation_rule.json`)은 두 방법에 같게 적용했다.

| 정책 | Checkpoint | M1 0cm | M2 2cm | M3 4cm | Base 대비 Holm p (M1 / M2 / M3) |
|---|---|---|---|---|---|
| Frozen SmolVLA (Base) | — | 94.0 | 81.0 | 47.0 | — |
| Residual-SAC s42 † | 12k | 96.0 | 85.5 | 56.5 | 1.0 / 0.86 / **0.017** |
| Residual-SAC s43 | 7k | 94.0 | 84.0 | 53.0 | 1.0 / 1.0 / 0.99 |
| Residual-SAC s44 | 6k | 94.0 | 84.0 | 52.0 | 1.0 / 1.0 / 1.0 |
| DSRL-SAC s42 | 15k | 96.0 | 83.5 | 58.0 | 1.0 / 1.0 / 0.071 |
| DSRL-SAC s43 (공식) ‡ | 2k | 90.0 | 81.0 | 52.5 | 1.0 / 1.0 / 1.0 |
| DSRL-SAC s43 (민감도) ‡ | 13k | 92.0 | 81.5 | 50.5 | 1.0 / 1.0 / 1.0 |
| DSRL-SAC s44 | 7k | 90.0 | 82.5 | 58.5 | 1.0 / 1.0 / 0.056 |

- † **Residual seed 42:** 설정(고정 entropy 계수, 6D, 무작위 방향)을 이전 run들의 test 결과를 보고 골랐다. 그래서 seed 42의 test는 완전히 독립적인 검정이 아니다. seed 43/44는 어떤 선택에도 쓰지 않았다.
- ‡ **DSRL seed 43:**
  - 규칙대로 선정된 2k checkpoint는 SAC 업데이트가 0번인 actor다(warmup 중). 학습한 17개 후보 중 이를 넘은 것이 없었다.
  - 두 후보를 모두 평가한 뒤에 바꾸면 사후 선택이 되므로, 규칙을 바꾸지 않은 2k를 공식으로 두고 13k는 민감도 분석으로 싣는다.
  - 어느 쪽을 써도 결론은 같다.
- 검정: 에피소드별 paired sign-flip permutation(200,000회), 방법마다 9개 검정에 Holm 보정, 95% paired bootstrap CI(10,000회).
- 세부: [Residual](docs/residual-robustness-evaluation.md) §3, [DSRL](docs/dsrl-test.md) §3

**학습 seed 평균 성공률 % [95% seed bootstrap 구간]**

| 정책 | M1 0cm | M2 2cm | M3 4cm |
|---|---:|---:|---:|
| Frozen SmolVLA | 94.0 | 81.0 | 47.0 |
| Residual-SAC (42/43/44) | 94.7 [94.0, 96.0] | 84.5 [84.0, 85.5] | 53.8 [52.0, 56.5] |
| DSRL-SAC (42/43/44, 공식 s43 2k) | 92.0 [90.0, 96.0] | 82.3 [81.0, 83.5] | 56.3 [52.5, 58.5] |

- seed별 성공률 3개를 복원추출하는 27개 순서 있는 표본의 평균을 전부 계산했다. 경험적 역누적분포의 2.5·97.5분위는 n=3에서 관측 최솟값·최댓값이 된다. 이 구간은 거친 기술 통계이며, 위·아래의 에피소드 단위 paired bootstrap과 계산 단위가 다르다. Frozen Base에는 학습 seed가 없다.
- DSRL은 **학습하지 않은 Gaussian latent** 대조군도 평가했다. 4cm에서 Frozen Base 대비 +2.0%p였고, 세부 결과는 [DSRL 보고서](docs/dsrl-test.md) §3에 있다. 정책 성능과 개입 자체의 효과를 구분하기 위한 대조군이다.

**DSRL − Residual (같은 seed, 에피소드별 paired)**

| | M1 | M2 | M3 |
|---|---|---|---|
| 차이 범위 (%p) | −4.0 ~ 0.0 | −3.0 ~ −1.5 | −2.5 ~ +6.5 |
| Holm p | ≥ 0.58 | ≥ 0.58 | ≥ 0.58 |

- 50 에피소드 설계에서 M2/M3의 95% CI 반폭은 약 ±5~7%p다. 따라서 두 방법의 관계는 "차이 없음"이 아니라 **"구분 불가"**다.
- 출처: [DSRL](docs/dsrl-test.md) §4

### 2.2 최종 20k checkpoint (보조)

| 방법 | M1 | M2 | M3 | Base 대비 M2 (%p) |
|---|---|---|---|---|
| Residual-SAC s42 / s43 / s44 | 94 / 92 / 90 | 82.0 / 76.5 / 78.0 | 54.0 / 48.0 / 50.0 | +1.0 / −4.5 / −3.0 |
| DSRL-SAC s42 / s43 / s44 | 84 / 82 / 78 | 71.0 / 66.0 / 62.0 | 41.0 / 40.0 / 37.5 | −10.0 / −15.0 / −19.0 |

- Validation 최고점은 DSRL seed 43(2k, 업데이트 0번)을 빼면 학습 중반(6k~15k)에 있었다. 끝까지 학습한 정책은 더 나쁘다.
- DSRL 최종 정책은 latent가 한쪽으로 크게 치우쳐 +x 교란에서 무너진다([DSRL](docs/dsrl-test.md) §5).

### 2.2a 후속 대조군: 무학습 Random Residual

6D 팔 보정, 계수 0.1, 그리퍼 제외는 학습된 Residual-SAC와 같다. 무학습 정책은 매 control step에 독립적인 tanh(N(0,1)) 벡터를 사용했다. 정책 RNG seed 42/43/44, 교란 9조건, 조건당 동일한 초기 상태와 VLA noise seed 50개(0–49)로 총 1,350 에피소드를 평가했다. 실제 보정 norm 평균은 약 0.1517이었다.

| 정책 | M1 (0cm) | M2 (2cm) | M3 (4cm) |
|---|---:|---:|---:|
| Frozen Base | 94.0 | 81.0 | 47.0 |
| Random Residual (42) | 86.0 | 79.5 | 48.5 |
| Random Residual (43) | 90.0 | 78.5 | 54.0 |
| Random Residual (44) | 90.0 | 77.0 | 46.0 |
| Random Residual (평균) | 88.7 | 78.3 | 49.5 |
| Residual-SAC (평균) | 94.7 | 84.5 | 53.8 |

4cm에서는 무학습 보정도 Frozen Base보다 평균 +2.5%p 높았지만 0cm 및 2cm 성능은 낮아졌다. 학습된 Residual-SAC는 무학습 보정보다 세 조건 모두 높았다(4cm +4.3%p). 이는 기술적 비교이며 통계적 유의성을 확인한 결과는 아니다. [조건별 집계 CSV](docs/evidence/random_residual/success_counts.csv).


### 2.3 교란 시점 일반화 (Residual-SAC, Dynamic LIBERO v2, 학습하지 않은 조건)

- 4방향 평균 성공률(%)이다. 모든 run에서 교란 적용률은 100%이고, 거부와 미발생은 0건이다.

| 크기 | 시점 | EEF 거리 | Base | Residual s42 / s43 / s44 | Residual − Base (%p) |
|---|---|---|---|---|---|
| 2cm | Early (legacy) | 17.1~18.0cm | 81.0 | 85.5 / 84.0 / 84.0 | +3.0 ~ +4.5 |
| 2cm | Middle | 14.0~15.0cm | 81.0 | 83.5 / 82.0 / 78.0 | −3.0 ~ +2.5 |
| 2cm | Late | 8.9~10.0cm | 79.5 | 80.0 / 81.0 / 80.5 | +0.5 ~ +1.5 |
| 4cm | Early (legacy) | 17.1~18.0cm | 47.0 | 56.5 / 53.0 / 52.0 | +5.0 ~ +9.5 |
| 4cm | Middle | 14.0~15.0cm | 48.0 | 50.0 / 55.5 / 49.5 | +1.5 ~ +7.5 |
| 4cm | Late | 8.9~10.0cm | 43.0 | 47.0 / 43.5 / 47.0 | +0.5 ~ +4.0 |

- Middle/Late에서는 Holm 보정 후 유의한 결과가 없다(2cm는 모두 1.0, 4cm는 최소 0.26).
- 정책 간 교란 발생 step 차이는 0.5 step 이내다.
- 세부: [docs/residual-v2-generalization.md](docs/residual-v2-generalization.md)
- DSRL은 이 평가를 아직 하지 않았다. 같은 세트(`timing_middle`, `timing_late`)와 같은 스크립트 구조로 비교할 수 있다.

### 2.4 반응적 보정 검사

| 검사 | Residual-SAC | DSRL-SAC |
|---|---|---|
| 교란 후 개입 OFF ablation | Early·Middle·Late, 2cm·4cm 모두 유의한 손실 없음(가장 작은 p = 0.08, s44 Early 4cm). Late +x 4cm는 OFF 쪽이 2~4%p 높음 | Early만 평가. 4cm: s42는 OFF에서 −8.5%p(58.0 → 49.5, p = 0.014)로 Base 수준이 된다. s44는 손실이 없고(−2.0%p, p = 0.64) OFF에서도 Base 대비 +9.5%p다. s43은 구분되지 않는다. 2cm는 모두 유의한 손실이 없다. p는 보정하지 않은 값이다 |
| 같은 직전 상태에서 방향만 바꾼 분기 | 방향 특이 / 공통 residual = 0.06~0.21. 직후(k=1) 방향 특이 성분 ≤ 2e-5 | 하지 않음 |
| 판정 | **방향과 무관한 고정 보정.** Reactive Adaptation 아님 | **seed에 따라 다르다.** s44는 교란 이전 latent에서 이득이 나오고, s42는 교란 이후 latent가 필요하다(방향에 반응하는지는 미확인). Reactive Adaptation의 일관된 근거 없음 |

- DSRL 출처: [docs/dsrl-test.md](docs/dsrl-test.md) §3.7. seed 42의 p = 0.014는 8개 비교에 Bonferroni를 적용하면 0.05를 넘는다.

## 3. 환경: Dynamic LIBERO v2

- LIBERO-Object task 0("pick up the alphabet soup and place it in the basket")
- `lerobot/smolvla_libero`를 frozen 상태로 쓴다. `n_action_steps=10`이다.
- 교란: 목표 물체를 ±x/±y로 한 번 평행이동한다. 로봇 접촉 중이거나 물체가 들린 상태에서는 하지 않고, 충돌과 작업공간 경계를 검사한다.
- 시뮬레이터 좌표는 정책 관측에 넣지 않는다.

| Split | 세트 / 프리셋 | 조건 | 용도 |
|---|---|---|---|
| `train` | `train_v1` | legacy 18cm 진입, 에피소드마다 ±x/±y 무작위, 2cm, 280 step | 두 방법 공통 학습 조건 |
| `eval_primary` | `primary` | 0cm, ±x/±y 2cm, 280 step, 50 ep | 공식 지표 |
| `eval_secondary` | `distance_4cm`, `timing_middle`, `timing_late` 등 | 학습하지 않은 크기와 시점 | 보조 평가 (따로 보고) |
| `eval_ood` | `ood_spatial` | 초기 물체 위치 ±2.5cm (BDDL 영역 안) | OOD 옵션 |
| `diagnostic` | `horizon400` 등 | 400 step 등 | 진단 전용 |

결과 해석의 전제가 되는 환경 측정값:
1. Task 0의 목표 물체는 50개 init state 모두에서 같은 위치에 있다(LIBERO 원본 그대로).
2. legacy 교란은 사실상 EEF가 18cm 안으로 들어오는 순간(step 27~39)에만 발생한다.
3. ±y 4cm는 280 step 제한에 의해 결과가 잘린다(400 step 진단은 [Residual 보고서](docs/residual-robustness-evaluation.md) §5.3).

사양, `info` 키, DSRL 연동 방법, 검증 결과는 [docs/dynamic_libero_v2.md](docs/dynamic_libero_v2.md)에 있다.

## 4. 실행 방법 (서버 `summit2`)

```bash
cd ~/rf/steer-frozen-vla
source scripts/server_env.sh <gpu>      # $PY, LIBERO 경로, EGL 설정 (설치·환경 변경 없음)
# 최초 1회: configs/libero/config.yaml, results/artifacts.json 이 필요하다 (docs/day1-runbook.md)
```

**테스트**

```bash
CUDA_VISIBLE_DEVICES= "$PY" -m pytest -q -p no:cacheprovider tests            # 106 passed, 11 skipped
DLV2_SIM=1 "$PY" -m pytest -q -p no:cacheprovider tests/test_dynamic_libero_v2_sim.py   # 실제 LIBERO 11개
bash scripts/smoke_dsrl.sh [gpu]          # DSRL: 단위 테스트, 짧은 학습, 평가, 기록 결과 회귀 비교 (~10분)
# Residual: 기존 공식 평가를 v2 legacy 경로로 5 에피소드씩 다시 돌려 step 단위로 비교
OUT=results/smoke_residual EPISODES=5 JOBS=4 scripts/run_v2_generalization.sh \
    docs/evidence/residual_v2_generalization/jobs_smoke.txt
"$PY" scripts/check_v2_eval_smoke.py results/smoke_residual --v1-dir results/residual_robustness/evals
```

**학습 (seed당 약 20~30분, 20,000 control step)**

```bash
scripts/launch_residual_variant.sh 6d_rand_fixa001 <gpu> <seed>            # Residual-SAC
"$PY" -B train_dsrl.py --preset train_v1 --seed <seed> --run-dir results/dsrl_train_v1_s<seed>   # DSRL-SAC
```

### Residual-SAC 학습 체크포인트 다운로드

[GitHub Release](https://github.com/reinforcementlearning-project/steer-frozen-vla/releases/tag/residual-checkpoints-v1) · [직접 다운로드 (.tar.gz, 7.7 MB)](https://github.com/reinforcementlearning-project/steer-frozen-vla/releases/download/residual-checkpoints-v1/residual-selected-checkpoints.tar.gz)

공식 평가에 사용한 trainer 체크포인트 원본 3개(seed 42: 12k, seed 43: 7k, seed 44: 6k)와 파일별 `SHA256SUMS`를 포함한다. DSRL 및 Frozen SmolVLA는 포함하지 않았다.

```bash
archive=residual-selected-checkpoints.tar.gz
curl -fL https://github.com/reinforcementlearning-project/steer-frozen-vla/releases/download/residual-checkpoints-v1/$archive -o "$archive" &&
  printf '%s  %s\n' '2c6883aa25b5e47d2d97613f6c06833ded5b5ebbc794da82b142014aa5b65987' "$archive" | sha256sum -c - &&
  mkdir -p results/released-residual &&
  tar -xzf "$archive" -C results/released-residual &&
  (cd results/released-residual && sha256sum -c SHA256SUMS)
```

검증 후 `scripts/eval_residual.py --checkpoint <ckpt>`에 해당 seed의 `.pt` 파일을 지정한다. Frozen SmolVLA는 별도로 준비한다.

### DSRL-SAC 학습 체크포인트 다운로드

[GitHub Release](https://github.com/reinforcementlearning-project/steer-frozen-vla/releases/tag/dsrl-checkpoints-v1) · [직접 다운로드 (.tar.gz, 9.0 MB)](https://github.com/reinforcementlearning-project/steer-frozen-vla/releases/download/dsrl-checkpoints-v1/dsrl-selected-checkpoints.tar.gz)

공식 평가에 사용한 seed 42 (15k), 43 (2k; SAC update 0), 44 (7k)와 seed 43의 13k 민감도 분석 체크포인트를 포함한다. 아카이브 SHA256: `990b3cf6272b8eadb65f94903dd139c3bf379ba54974047a9d8a363ffa6806ea`. 압축 해제 후 `sha256sum -c SHA256SUMS`로 각 파일을 검증한다. 평가 디렉터리 구성은 Release의 안내를 참고한다.


**Checkpoint 선정과 평가**

```bash
scripts/validate_checkpoints.sh <residual run dir>              # validation (eval seed 1000) → selection.json
scripts/run_robustness_chain.sh <seed>                          # Residual: 선정 + 9개 조건 test + ablation
"$PY" scripts/eval_residual.py --checkpoint <ckpt> --v2-set timing_middle --v2-condition=+y2 \
    --episodes 50 --seed 0 --out results/x.json                 # Residual: v2 세트 평가
"$PY" -B scripts/eval_dsrl.py --policy <ckpt|base|gaussian> --set primary --condition=+x2 --out results/y.json
```

**분석**
- `scripts/analyze_residual_robustness.py`: Residual 공식 평가
- `scripts/analyze_v2_generalization.py --distance 2|4`: Residual 교란 시점 일반화
- `scripts/analyze_dsrl_validation.py`, `scripts/analyze_dsrl_test.py`: DSRL

`-`로 시작하는 조건은 `--condition=-x2`처럼 `=`를 붙여 넘긴다.

## 5. 공통 SAC 설정 이슈 (두 방법 공통, 미해결)

- **측정:**
  - `rl/` SAC는 entropy 계수를 고정(0.01)하면 매 step entropy 보너스를 Q에 더한다.
  - 280 step 시간 초과는 bootstrap되므로, 이 보너스가 누적되어 sparse 성공 보상(최대 1)을 넘는다.
  - 그 결과 Q 평균이 Residual은 2.0~2.1, DSRL은 1.3~1.4에 이른다.
  - DSRL critic은 15k 이후 세 seed 모두에서 시간 초과 에피소드를 성공 에피소드보다 높게 평가한다.
- **추정:** 학습 후반의 성능 하락(§2.2)의 원인 후보다. 설정을 고쳐 다시 학습하는 확인 실험은 하지 않았다.
- 참고: Residual의 고정 계수 0.01은, auto-α가 0.003~0.005까지 떨어지면서 entropy가 붕괴하고 단일 방향 편향이 생긴 문제를 피하려고 고른 값이다([진단 보고서](docs/residual-s42-diagnostics.md)).
- 출처: [DSRL validation](docs/dsrl-validation.md) §5

## 6. 문서

| 문서 | 내용 |
|---|---|
| [docs/dynamic_libero_v2.md](docs/dynamic_libero_v2.md) | 공통 환경 사양, `info` 키, 학습·평가 split, DSRL 연동, 시뮬레이터 검증 |
| [docs/residual-s42-diagnostics.md](docs/residual-s42-diagnostics.md) | Residual seed 42: auto-α entropy 붕괴 진단, 6D, 무작위 방향, 고정 계수 선택 경위 |
| [docs/residual-robustness-evaluation.md](docs/residual-robustness-evaluation.md) | Residual 3 seed 공식 평가, 적응 검사(C1~C4), 환경 검증, 400 step 진단 |
| [docs/residual-v2-generalization.md](docs/residual-v2-generalization.md) | Residual Early/Middle/Late × 2cm/4cm 일반화, ablation, 분기 분석 |
| [docs/dsrl-validation.md](docs/dsrl-validation.md) | DSRL 학습, checkpoint 선정, 공통 SAC 설정 문제 |
| [docs/dsrl-test.md](docs/dsrl-test.md) | DSRL 공식 평가, Residual과의 paired 비교, 교란 후 개입 ablation |
| [docs/day1-runbook.md](docs/day1-runbook.md), [docs/day1-results.md](docs/day1-results.md), [docs/residual-seed42-training.md](docs/residual-seed42-training.md) | 초기 환경 구성과 파이프라인 검증 기록 |

- 증거(CSV, JSON, 그림, 에피소드 단위 결과): `docs/evidence/<보고서별>/`
- 전체 원본 평가 보고서와 학습 기록: 서버 `results/` (git 미추적). 공식 Residual-SAC 선정 체크포인트 3개는 §4의 공개 Release에 별도 게시했다.

## 7. 저장소 구조

```
rl/                          공통 SAC (SACAgent, ReplayBuffer, OffPolicyTrainer) — rl/README.md
envs/
  libero_env.py              LeRobot LiberoEnv 생성
  perturbation.py            v1 DynamicLibero (legacy 18cm 규칙)
  dynamic_libero.py          v2 wrapper (Early/Middle/Late, chunk phase, OOD 초기 위치, info 계약)
  dynamic_libero_config.py   설정, 프리셋, make_dynamic_libero
configs/
  dynamic_libero_v2.yaml     학습·평가 split
  validation_rule.json       checkpoint 선정 규칙 (두 방법 공통)
  robustness_protocol.json   사전 등록 분석 프로토콜
models/
  smolvla_wrapper.py         Frozen SmolVLA (chunk queue)
  noise_wrapper.py           DSRL noise 주입
policies/
  residual_policy.py         ResidualEnv (Residual-SAC)
  noise_policy.py            DSRL noise-latent env
train_residual.py, train_dsrl.py
scripts/                     평가, validation, 분석, smoke, 실행 스크립트
tests/                       단위 테스트 + 시뮬레이터 테스트 (DLV2_SIM=1)
docs/                        보고서와 evidence
results/                     학습·평가 원본 (git 제외)
```

## 8. 진행 상황

| 모듈 | 담당 | 상태 |
|---|---|---|
| `rl/` 공통 SAC | 이다혜 | ✅ 구현·테스트 완료. 고정 entropy 계수와 시간 초과 bootstrap 문제는 미해결(§5) |
| `models/noise_wrapper.py`, `policies/noise_policy.py`, `train_dsrl.py` | 이다혜 | ✅ 3 seed 학습, validation 선정, 공식 평가 완료 |
| `envs/` Dynamic LIBERO v1/v2 | 이승연 | ✅ v2 구현, 시뮬레이터 및 Frozen VLA 검증, legacy 결과 재현 |
| `models/smolvla_wrapper.py` | 이승연 | ✅ Frozen checkpoint, chunk 재계획 주기 검증 |
| `policies/residual_policy.py`, `train_residual.py` | 이승연 | ✅ 3 seed 학습, 선정, 공식 평가, v2 일반화 평가 완료 |
| DSRL 교란 후 개입 ablation | 이다혜 | ✅ 완료 ([docs/dsrl-test.md](docs/dsrl-test.md) §3.7) |
| DSRL 방향 분기 분석, v2 시점 평가 | 이다혜 | ⬜ 하지 않음 |
| 공통 SAC 설정 수정 후 재학습 | 공동 | ⬜ 하지 않음 (범위 밖) |

## 9. 한계

- Task 하나이고, 목표 물체 위치는 고정이다(원본 init state 50개).
- 공식 지표의 교란은 하나의 시점(18cm 진입), 4방향, 2개 크기다.
- 조건당 50 에피소드라서 5%p 이하의 차이는 구분할 수 없다. seed는 3개라 seed 수준 검정은 하지 않고 범위만 서술했다.
- Residual seed 42는 완전히 독립적인 test가 아니다. DSRL 검정 방법은 test 후에 Residual 프로토콜을 그대로 적용했다.
- 하이퍼파라미터 탐색은 하지 않았다. 각 방법은 고정 설정 하나에 대한 결과다.
- 학습 granularity가 다르다. Residual은 step마다 행동하고 step당 1회 업데이트, DSRL은 chunk마다 행동하고 결정당 10회 업데이트한다. 20k step 동안 업데이트 수는 약 1.9만 대 1.8만이다.

### 후속 대조군 재현 및 추가 실험

1. **Random Residual 대조군 (완료).** 같은 6D 팔, 보정 계수 0.1, 그리퍼 제외, control step마다 보정. `scripts/eval_residual.py --random-residual-seed`에 무학습 모드와 독립 정책 RNG를 구현했다. 초기 상태·VLA noise seed를 0–49로 고정하고 정책 RNG seed 42/43/44를 분리한다. 매 step `tanh(N(0,1))` 6개를 넣어 [-1,1] 범위를 맞추고, 0cm와 ±x/±y 2·4cm의 9조건 × 50회로 Frozen Base 및 선정 Residual과 비교한다. 실제 보정 norm도 보고한다. 고정 분산에서 크기 불일치가 크면 별도 validation에서 분산을 맞춘 민감도 분석을 사전에 정한다.
   서버 실행 예시(검증용 첫 명령은 1 episode, 공식 비교는 아래 전체 27 job):

   ```bash
   source scripts/server_env.sh 0
   "$PY" -B scripts/eval_residual.py --random-residual-seed 42 --v2-set primary \
     --v2-condition=+x2 --episodes 1 --seed 0 --out results/random_residual/smoke_s42_px2.json
   for seed in 42 43 44; do
     for cond in 0cm +x2 -x2 +y2 -y2 +x4 -x4 +y4 -y4; do
       set=primary
       [[ "$cond" != *4 ]] || set=distance_4cm
       "$PY" -B scripts/eval_residual.py --random-residual-seed "$seed" --v2-set "$set" \
         --v2-condition="$cond" --episodes 50 --seed 0 \
         --out "results/random_residual/s${seed}_${cond}.json" || exit 1
     done
   done
   ```

2. **할인 민감도.** 현재 두 코드의 γ=0.99는 Residual의 1 control step과 DSRL의 10-step chunk에 각각 적용된다. DSRL에서 같은 control-step 목표를 맞추려면 길이 k인 chunk의 bootstrap에 0.99^k(정규 10-step에서 약 0.90438), chunk 내부 보상은 Σᵢ 0.99^i rᵢ로 합산해야 한다. k가 달라지는 짧은 chunk도 실제 길이를 기록한다. `train_dsrl.py --gamma 0.904382075`만 바꾸는 실행은 예정된 할인 민감도 검사지, 정확한 목표 일치가 아니다.
3. **보상·critic 진단.** 성공·시간 초과 종료의 Q, 엔트로피 보너스, 실제 성공률을 같은 seed에서 나란히 기록한다. 280 step이 과제의 유한 horizon인지 외부 truncation인지 먼저 명시하고, 의도한 목적에 맞는 timeout 처리와 entropy 설정을 한 번에 하나씩 바꿔 비교한다. 현재 결과만으로 원인을 확정하지 않는다.

## 10. 공통 SAC 사용법 (요약)

환경은 gymnasium API를 따르고 1-D `np.ndarray` 관측과 `info["success"]`를 반환한다. `info["vla_calls"]`를 넣으면 VLA 호출 수가 Budget으로 기록된다.

```python
from rl import ActionSpec, SACAgent, SACConfig, OffPolicyTrainer, TrainerConfig

spec = ActionSpec(dim=6, low=-1, high=1, name="residual")                    # Residual-SAC (6D)
# spec = ActionSpec(dim=latent_dim, low=-2.5, high=2.5, name="noise_latent")  # DSRL-SAC
agent = SACAgent(obs_dim=env.obs_dim, action_spec=spec, config=SACConfig(autotune_alpha=False, init_alpha=0.01))
trainer = OffPolicyTrainer(env, agent, TrainerConfig(total_env_steps=20_000, warmup_steps=1_000, run_dir="results/run"))
trainer.train()                     # 재시작: trainer.resume(); trainer.train()
```

- 검증: `rl/` 단위 테스트, Pendulum-v1 return −1252 → −109(12k step), resume과 checkpoint 재로드가 정상이다. 상세는 [rl/README.md](rl/README.md)에 있다.
- 실행 환경: Python 3.12.16, torch 2.7.1+cu126, LeRobot 0.6.2, hf-libero 0.1.4, robosuite 1.4.0, mujoco 3.8.1, GPU A10(summit2)

## 참고

- Policy Decorator (Residual RL), DSRL (Noise-Space RL), SmolVLA, LIBERO, LeRobot
- Haarnoja et al., *Soft Actor-Critic Algorithms and Applications*, 2018
