---
title: "DTCO 11 · Transistor가 두 배인데 cell 면적은 왜 같을까?"
description: "SKY130에서 고른 inverter와 NAND는 크기가 같습니다. 두 cell의 pin 위치와 모양을 비교하면 transistor 개수만으로는 알 수 없는 차이가 보입니다."
date: 2026-12-11 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, sky130, standard-cell]
topic: dtco
math: true
lang: ko
translation_key: dtco-11
series: dtco-from-scratch
series_order: 11
dtco_id: "11"
dtco_part: IV
image:
  path: /assets/img/posts/dtco/11-cover.png
  alt: "같은 크기의 inverter와 NAND2에서 A, B, Y pin의 위치와 모양을 비교한 그림"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/11-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1104
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Model card로는 주어진 치수의 transistor가 어떻게 동작할지 예측할 수 있습니다. 회로가 차지할 면적을 알려면 이웃한 transistor가 어느 부분을 함께 쓸 수 있는지, 어디에 배선을 연결할지도 알아야 합니다.

Inverter에 enable 입력을 추가한다고 합시다. Enable이 high일 때는 이전처럼 입력을 반전하고, low일 때는 입력과 관계없이 출력을 high로 유지하려고 합니다. 이 조건을 만족하는 회로가 바로 입력이 두 개인 NAND입니다. 기본적인 CMOS 회로로 만들면 transistor 수가 두 배로 늘어나는데, 배치 도구가 보고하는 **cell 면적은 그대로**일 수 있습니다. 어떻게 그럴 수 있을까요?

공개된 SKY130 high-density library에서 [이 inverter](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1.lef)와 [이 NAND](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/nand2/sky130_fd_sc_hd__nand2_1.lef)는 둘 다 가로 1.38 µm, 세로 2.72 µm입니다. 아래 그림에서 A라고 적힌 부분을 찾아보세요. 둘 다 입력인데 위치가 다릅니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 배선이 닿아야 할 곳, pin

Inverter의 입력 A 왼쪽 가장자리 근처까지 배선을 끌어왔다고 합시다. 같은 위치에 같은 방향으로 NAND를 놓으면 배선 끝이 A가 아니라 **B** 근처에 옵니다. 여기에 그대로 연결해도 될까요?

원래 입력 신호를 `data`라고 부르겠습니다. 먼저 `A = data`, `B = enable`로 연결해 보죠. Enable이 high이면 data까지 high여야 출력에서 ground까지 전류가 흐를 길이 생깁니다. 반면 enable이 low이면 B에 연결된 NMOS가 꺼져서 그 길이 끊기고, PMOS가 켜져서 출력이 high가 됩니다. 두 입력을 바꿔도 결과는 같습니다. 기존 배선이 B에 더 가깝다면 data를 B에 연결하고 **enable을 A에 연결**해도 됩니다. 논리 연산의 결과는 같지만 배선 길이와 delay는 달라질 수 있습니다.

**Standard cell**은 같은 회로를 여러 곳에 쓸 수 있도록 외곽선과 배치 가능한 방향, 전기적 특성, 배선을 연결할 위치까지 정해 둔 설계 단위입니다. 보통 한 줄에 놓는 cell은 높이가 같고, 가로로는 site라는 배치 단위에 맞춰 나란히 놓습니다. 같은 기능이라도 drive strength가 더 큰 cell은 site를 몇 개 더 차지하기도 합니다.

전기적으로 서로 연결해야 하는 단자들을 묶어서 **net**이라고 부릅니다. **Pin**은 cell에서 신호나 전원을 연결하는 단자입니다. 같은 pin을 여러 개의 사각형으로 표시할 수도 있습니다.

그림에서 세로로 긴 Y는 출력입니다. Y를 이루는 사각형마다 배선을 따로 연결할 필요는 없습니다. 배선 도구인 router가 규칙에 맞게 연결할 위치를 한 군데라도 찾으면 됩니다. 그림에서 배선과 pin이 겹친다고 다 연결할 수 있는 건 아닙니다. 서로 다른 층을 연결하는 **via**를 놓을 때는 그 주변을 금속이 충분히 감싸야 하고 이웃 배선과의 간격도 확보해야 합니다. 이처럼 배선이 pin에 어떻게 접근할 수 있는지 따지는 문제가 [detailed routing의 pin access](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html)입니다.

## A는 transistor의 어디에 연결될까?

회로도에서 한 가닥의 선이 여러 갈래로 나뉘어도 중간에 소자가 없다면 모두 같은 이름을 붙일 수 있습니다. 이렇게 붙인 이름마다 어떤 소자의 어떤 단자가 연결되는지 적어 놓은 목록이 **netlist**입니다. Transistor 단위의 netlist에는 논리 기호에 표시하지 않은 단자도 나옵니다. Layout이 맞는지 확인하려면 한 단자에서 시작해 배선을 따라가 보세요. 끝에서 만나는 단자들이 netlist에 적힌 대로인지 비교하면 됩니다.

[Inverter의 transistor netlist](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1.spice)를 보면 A는 두 transistor의 gate에 연결됩니다. Y는 두 transistor의 diffusion 단자 중 하나씩에 연결되고, 나머지 단자는 각각 전원과 ground에 연결됩니다. 논리 기호에는 대개 생략하지만 두 소자의 body를 어디에 연결하는지도 전기적으로 중요합니다.

{% include dtco/diagram.html panel="2" %}

Planar transistor를 위에서 내려다보면 gate가 active 영역을 가로지르는 자리에 channel이 생깁니다. 그 양쪽이 source와 drain입니다. 여기에 contact를 놓아 가까운 배선과 연결합니다. 그림에서 선이 교차하더라도 실제 공정에서 해당 층이 서로 이어지는 구조가 아니면 **전기적으로 연결되지 않습니다**.

이번에는 NMOS 두 개를 직렬로 연결해 보세요. 두 gate 사이에 있는 하나의 diffusion을 출력 쪽 NMOS의 source와 ground 쪽 NMOS의 drain으로 함께 쓰기도 합니다. 이곳은 회로 내부의 접점이므로 밖에서 배선을 연결할 pin도 필요하지 않습니다.

NAND에서 병렬로 연결한 두 PMOS는 gate 사이의 diffusion 하나를 drain으로 공유할 수 있습니다. 이곳을 Y에 연결하고 양쪽 바깥의 diffusion을 전원에 연결하면 출력에 붙는 PMOS drain 영역은 한 곳으로 줄어듭니다. 첫 그림에서 NAND의 Y pin 윗부분이 가운데에 있는 것도 이 배치와 맞습니다. Cell 면적을 가늠하려면 소자 개수와 함께 **어떤 영역을 공유할 수 있고 contact가 몇 개 필요한지**도 따져야 합니다.

{% include dtco/diagram.html panel="3" %}

그림 아래쪽의 diffusion은 왼쪽부터 Y, 내부 node X, ground 순입니다. Y와 X 사이의 channel은 gate A가, X와 ground 사이의 channel은 gate B가 제어합니다. A가 high이고 B가 low이면 출력에서 A 쪽 NMOS를 통해 X가 충전될 수 있습니다. 반대로 B가 high이고 A가 low이면 X의 전압은 ground에 가깝습니다. 어느 쪽이든 나머지 입력이 high로 바뀌면 Y에서 ground까지 전류가 흐릅니다. 이때 X에서 빼내야 할 전하량은 입력이 바뀐 순서에 따라 다릅니다. 외부 배선이 없어도 두 입력의 delay가 다를 수 있는 이유입니다.

이런 식으로 transistor가 차지하는 공간을 줄일 수 있습니다. 앞서 본 두 cell이 구체적으로 어떻게 같은 크기에 들어갔는지 확인하려면 [SKY130 inverter layout](https://skywater-pdk.readthedocs.io/en/main/contents/libraries/sky130_fd_sc_hd/cells/inv/README.html)과 [NAND layout](https://skywater-pdk.readthedocs.io/en/main/contents/libraries/sky130_fd_sc_hd/cells/nand2/README.html)을 나란히 놓고 비교해야 합니다. Pin만 그려 놓은 그림으로는 active 영역이 어디까지 이어지는지 알 수 없습니다.

## 배치 도구가 읽는 정보

**GDSII**에는 실제 layout을 이루는 도형과 그 계층 구조가 들어 있습니다. 반면 **LEF**에는 배치와 배선에 필요한 정보만 추려서 담습니다. Cell의 외곽선과 pin, 배선이 지나갈 수 없는 영역 등이 대표적입니다. 공정용 LEF에는 각 층의 정보와 배선 규칙도 담깁니다. 한 층에서 비어 보이는 공간이라도 다른 층에서 소자를 분리하거나, contact를 금속으로 감싸거나, 전원을 연결하거나, 옆 cell에서 배선을 끌어오는 데 필요할 수 있습니다.

앞에서 링크한 inverter LEF에서 `PIN A`를 찾아보세요. `PORT` 아래에 있는 `LAYER li1`은 cell 내부에서 짧은 배선을 연결하는 층을 가리킵니다. `RECT` 뒤의 숫자 네 개는 왼쪽 아래와 오른쪽 위 꼭짓점의 좌표입니다. **시작점과 가로·세로 길이가 아닙니다.** 따라서 A의 가로 길이는 0.650 − 0.320 = 0.330 µm이고, 세로 길이는 1.315 − 1.075 = 0.240 µm입니다. MOSFET의 channel 크기가 아니라 cell 외부에서 배선을 연결할 수 있는 도체의 크기입니다.

같은 방법으로 `PIN Y`도 찾아보세요. 이쪽은 한 port에 사각형이 세 개 있습니다. 가운데가 잘록해서 위쪽보다 배선을 연결할 수 있는 가로 범위가 작습니다. 사각형 세 개를 한꺼번에 감싸는 큰 사각형 하나로 바꿔 그리면 실제로는 금속이 없는 자리에도 배선을 연결할 수 있는 것처럼 보입니다.

아래에서 작은 사각형을 입력 pin 안에 넣어 보세요. 사각형의 네 변이 모두 pin 안에 들어가는지만 확인합니다. 실제로 연결할 수 있는지 판단하려면 공정 규칙과 주변의 도형도 확인해야 합니다.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>연습: 한 변이 0.08 µm인 사각형의 중심을 어디에 두면 될까요?</summary>

중심을 y = 1.200 µm에 놓으면 세로로는 INV.A와 NAND.B에 모두 들어갑니다. 사각형은 중심에서 좌우로 0.040 µm씩 차지하므로 각 pin의 왼쪽 경계 좌표에는 이 값을 더하고 오른쪽 경계 좌표에서는 빼면 됩니다. 중심을 놓을 수 있는 구간은 INV.A에서 [0.360, 0.610] µm, NAND.B에서 [0.135, 0.390] µm입니다. 두 구간이 겹치는 [0.360, 0.390] µm의 폭은 0.030 µm밖에 안 됩니다. Router가 정해진 격자점에만 배선을 연결할 수 있다면, 두 pin이 겹쳐도 그 안에 격자점이 하나도 없을 수 있습니다. 위 실험에서 x = 0.375 µm로 맞춘 뒤 두 구간이 겹치는 곳을 살짝 벗어나 보세요.

</details>

<details markdown="1">
<summary>같은 좌표가 한쪽에서는 A, 다른 쪽에서는 B에 해당하는지 계산하기</summary>

아래 LEF 좌표의 단위는 µm이고, 두 cell 모두 왼쪽 아래가 원점입니다. 사각형의 한 변 길이의 절반을 h라고 할 때, 중심에서 상하좌우로 h만큼 떨어진 곳까지 모두 pin 안에 있어야 합니다. 중심만 확인할 때보다 엄격한 조건입니다.

```python
from math import isclose

pins = {"INV.A": (0.320, 1.075, 0.650, 1.315),
        "NAND.A": (0.940, 1.075, 1.275, 1.325),
        "NAND.B": (0.095, 1.055, 0.430, 1.325)}

def fits(pin, x, y, h):
    x0, y0, x1, y1 = pins[pin]
    return x0 <= x-h and x+h <= x1 and y0 <= y-h and y+h <= y1

print(1.38 * 2.72, "square micrometers")
assert isclose(1.38 * 2.72, 3.7536)
print([p for p in pins if fits(p, 0.375, 1.2, 0.04)])
assert [p for p in pins if fits(p, 0.375, 1.2, 0.04)] == ["INV.A", "NAND.B"]
```

이 중심에서 두 pin의 경계까지 잰 거리 중 가장 짧은 값은 각각 0.055 µm입니다. 따라서 한 변의 길이가 0.11 µm를 넘으면 어느 쪽에도 들어가지 않습니다.

</details>

## Transistor를 하나 없애면 그만큼 자리가 날까?

Pin과 전원 배선은 그대로 두고 cell 경계에 적용하는 규칙도 그대로 둔 채 transistor 하나를 줄였다고 합시다. 그러면 cell 면적도 줄어들까요? 실제로 가로 길이를 site 하나만큼 줄였다면 전체 block도 작아질까요?

<details markdown="1">
<summary>Cell과 block의 면적이 그대로일 수 있는 두 가지 이유</summary>

Cell의 경계를 적어도 site 하나만큼 옮길 수 있어야 배치 면적이 줄어듭니다. 옆 cell의 active 영역과 분리하는 **diffusion break** 때문에 기존 경계를 유지해야 할 수도 있습니다. 한 줄에서 site 하나를 아꼈더라도 다른 줄이 더 길거나, 큰 메모리 회로인 macro가 있거나, 배선 공간이 부족하면 block 외곽선은 그대로입니다. 대신 비어 있는 자리에 다른 cell을 배치할 여유가 생깁니다.

</details>

처음의 SKY130 두 cell은 LEF에 적힌 크기가 같으므로 바꿔 놓아도 남는 자리는 없습니다. 반면 router는 입력을 하나 더 연결해야 합니다. 한 줄에 놓을 cell의 높이를 줄이려고 할 때 transistor만큼 배선이 중요한 이유입니다.
