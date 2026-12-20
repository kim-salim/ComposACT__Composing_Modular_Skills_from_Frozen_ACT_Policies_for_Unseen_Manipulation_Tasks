# 30 Hz(33.333 ms) 제어주기 기준 A→Bridge 실시간성

## 측정 정의

논문 38-task 범위와 실행 identity가 일치하는 엄격 코호트 31개 전환을 사용한다. 계산 기준은 반올림한 33 ms가 아니라 정확한 30 Hz 주기다.

\[
T_c = \frac{1000}{30}=33.333\ \mathrm{ms}
\]

\[
\Delta t_i=t_{\mathrm{first\ Bridge},i}-t_{\mathrm{last\ source},i}
\]

\[
e_i=\Delta t_i-T_c
\]

- `Δt`: 마지막 source-policy 명령부터 첫 Bridge 명령까지의 전체 경계 간격.
- `e`: 33.333 ms 명목 제어주기를 제외한 주기 초과시간(control-period overrun).
- strict deadline miss: `Δt > 33.333 ms`.
- full-slot loss: `Δt ≥ 66.667 ms`. 두 명령 사이에 하나의 명목 갱신 슬롯이 완전히 빠질 수 있는 보수적 경계다.

## 핵심 결과

| 지표 | 결과 |
|---|---:|
| 표본 | 31 transitions, 30 runs, 9 operator pairs |
| 명목 제어주기 | 33.333 ms |
| A→Bridge 전체 경계 간격 | 37.705 ± 2.911 ms |
| 전체 경계 간격 Median [IQR] | 37.779 [4.381] ms |
| 전체 경계 간격 P95 / Max | 41.868 / 45.138 ms |
| 제어주기 초과시간 | **4.371 ± 2.911 ms** |
| 초과시간 Median [IQR] | 4.446 [4.381] ms |
| 초과시간 P95 / Max | 8.535 / 11.805 ms |
| 평균 주기 초과율 | **13.114%** |
| P95 / 최대 주기 초과율 | 25.605% / 35.415% |
| strict 33.333 ms deadline miss | 29/31 (93.548%) |
| full-slot loss(≥66.667 ms) | 0/31 (0%) |

초과시간 최솟값은 −0.201 ms다. 이는 음의 지연이 아니라 해당 경계가 33.132 ms로 명목 주기보다 0.201 ms 먼저 기록된 scheduling jitter다.

## 주기 배수별 분포

| A→Bridge 경계 간격 | 전환 수 | 비율 |
|---|---:|---:|
| `Δt ≤ 1.00T` (≤33.333 ms) | 2 | 6.452% |
| `1.00T < Δt ≤ 1.05T` | 5 | 16.129% |
| `1.05T < Δt ≤ 1.10T` | 5 | 16.129% |
| `1.10T < Δt ≤ 1.25T` | 16 | 51.613% |
| `1.25T < Δt < 2.00T` | 3 | 9.677% |
| `Δt ≥ 2.00T` (full-slot loss) | 0 | 0% |

## 실시간성 해석

33.333 ms를 엄격한 hard deadline으로 두면 29/31 경계가 deadline을 초과했으므로, 이 결과로 hard real-time deadline 준수를 주장할 수 없다. 반면 최대 간격은 45.138 ms로 두 주기 66.667 ms보다 짧았고 full-slot loss는 0/31이었다. 따라서 현재 결과는 다음과 같이 해석한다.

- A→Bridge 전환은 평균 4.371 ms의 경계 overrun을 갖는다.
- 표본 내에서는 전환 때문에 완전한 제어 명령 슬롯이 빠진 사례가 없다.
- 시스템은 현재 측정 범위에서 **연속성을 유지한 soft real-time 제어**로 표현할 수 있다.
- 실제 TCP response latency나 hard real-time guarantee로 표현하지 않는다.

Bridge 생성은 비동기로 수행되며 그동안 source-policy 명령이 계속 흐른다. 따라서 Bridge 준비 계산시간 전체를 4.371 ms에 더하지 않는다. 이 지표는 오직 마지막 source `control_command`와 첫 Bridge `control_command` 사이에서 명목 제어주기를 초과한 시간이다.

## 데이터 범위 제한

- 전환 자체가 full takeover까지 완료된 표본이며 이후 전체 태스크 성공 여부와는 별도다.
- 9개 operator pair를 포함하며 38개 태스크의 모든 전환을 균등하게 대표하지 않는다.
- timestamp는 command-production 기준이다. 실제 TCP 응답 지연 측정값이 아니다.
