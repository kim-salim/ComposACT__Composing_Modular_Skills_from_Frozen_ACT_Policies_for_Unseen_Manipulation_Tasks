# ComposACT 논문 코드 사용 안내

이 저장소에는 2026년 9월 마지막 실험에 사용한 **v29** 정책 구성과 계획·전환·평가 코드가 들어 있습니다. 예전 로봇 원격조작 저장소와 독립적으로 사용할 수 있습니다.

## 정책 구성

| 정책 | 실험에 사용한 버전 |
| --- | --- |
| T1, T2, T3, T6, T11 | 기존 정책 유지 |
| T4, T5, T7, T8, T9 | 쿼터니언 변환으로 ZYZ 각도 표현을 통일한 Positive-B 데이터로 재학습 |
| T10 | 새로 시연한 **T10_1** 데이터로 학습한 Positive-B 40,000스텝 모델 |

T10의 동작 이름은 그대로 유지했습니다. 따라서 경로에 `T10.deliver_to_left_floor`가 표시되어도 실제 연결된 모델은 T10_1입니다. [버전별 대조표](policies.md)와 [정책별 파일 해시](../paper/policies.json)에서 세부 내역을 확인할 수 있습니다.

## 오프라인 실행

저장소 최상위 폴더에서 Python 3.12로 실행합니다. 이 과정은 로봇에 명령을 보내지 않습니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m paper.replay --task E020
python -m paper.replay --verify
python -m pytest -q tests
```

E020은 오른쪽 바닥에 있는 블록을 왼쪽 바닥으로 옮기는 예제입니다. T11의 집기 구간과 T10_1의 내려놓기 구간을 연결합니다. 두 구간의 비용 2와 정책 전환 비용 0.25를 합친 총비용은 2.25입니다.

`--verify`는 논문용 38개 과제의 경로와 비용을 확인합니다. 이어 전체 52개 시나리오에서 서랍과 컨테이너의 열림·닫힘 조건을 바꾼 120개 입력을 계획하고 컴파일합니다. 처음 실행하면 약 360MiB의 전환 참조 파일이 생성됩니다. 이 검증 결과로 실제 로봇의 성공률을 판단할 수는 없습니다.

시각화는 `bash gui/start_static_gui.sh 8765`로 시작한 후 [브라우저에서 열기](http://127.0.0.1:8765/)를 선택합니다. 정적 화면은 저장된 시나리오를 탐색하는 용도입니다.

## 실험 자료

- [논문용 38개 과제](../experiments/task_manifest_38.json)는 정책을 한 번 전환하는 과제 30개와 여러 번 전환하는 과제 8개로 구성됩니다.
- [30Hz 제어주기 분석](../experiments/results/realtime_33ms_report_ko.md)은 전환이 완료된 31개 표본에서 마지막 이전 정책 명령과 첫 Bridge 명령 사이의 간격을 다룹니다.
- 원본 영상과 데이터셋, 모델 가중치, 원본 실행 로그는 저장소에서 제외했습니다. 별도 파일을 보유한 경우 `python -m paper.check_assets --help`로 검증 방법을 확인할 수 있습니다.
