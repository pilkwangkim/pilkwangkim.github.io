---
title: "DTCO 04 - Cell 면적을 줄여도 신호가 제때 도착할까?"
description: "쓰기 신호가 NAND의 입력에서 배선 끝까지 가는 경로를 따라갑니다. Cell 높이를 줄였는데도 필요한 면적이 늘거나 배선이 길어지는 이유를 살펴봅니다."
date: 2026-11-30 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, sky130, standard-cell, cmos, interconnect]
topic: dtco
math: true
lang: ko
translation_key: dtco-04
series: dtco-from-scratch
series_order: 4
dtco_id: "04"
dtco_units: ["11-Standard-Cell-Layout","12-Cell-Height","13-Interconnect-RC"]
image:
  path: /assets/img/posts/dtco/11-cover.png
  alt: "같은 크기의 inverter와 NAND2에서 A, B, Y pin의 위치와 모양을 비교한 그림"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/11-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1296
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

메모리에 쓰기 요청을 보내는 회로가 있습니다. 요청 신호가 low가 되면 메모리에 데이터를 씁니다. 지금까지는 inverter 하나면 충분했습니다. 입력 신호가 high로 바뀌면 inverter 출력이 low가 되면서 쓰기를 요청했으니까요. 그런데 이제는 reset 중에 입력이 high로 바뀌더라도 메모리에 쓰기 요청이 들어가면 안 됩니다.

Inverter 대신 입력이 두 개인 NAND를 쓰고, 한쪽 입력에 enable 신호를 연결하면 됩니다. Reset 중에는 enable을 low로 둡니다. 다른 입력이 어떻게 바뀌든 출력은 high로 유지됩니다. Reset이 끝나고 enable이 high가 되면 이전처럼 inverter로 동작합니다. 일반적인 CMOS 회로라면 transistor가 두 개에서 네 개로 늘어납니다. Transistor가 늘어나면 channel도 더 필요하고 단자를 연결할 자리도 있어야 합니다. 얼핏 보면 옆 회로를 옮겨서 자리를 더 확보해야 할 것 같습니다. **기존 inverter 자리만으로는 부족할까요?**

여러 회로에서 가져다 쓸 수 있도록 미리 layout을 그려 둔 회로를 **standard cell**이라고 합니다. Cell을 놓을 자리를 한 줄씩 나누고, 각 줄을 다시 **placement site**라는 일정한 크기의 칸으로 나눕니다. 한 cell이 연달아 여러 칸을 차지하기도 합니다. 보통 같은 줄에 놓는 cell은 높이가 같고 전원 배선도 나란히 이어집니다. 각각의 cell을 어디에 어느 방향으로 놓을지 정하는 도구가 **placer**입니다. 두 cell의 외곽 크기가 같으면 기존 자리에 놓을 수 있어 보입니다. 그 방향으로 놓아도 되는지, 전원 rail이 맞는지는 따로 확인해야 합니다.

외곽선과 전원 rail이 맞아서 옆 cell을 옮길 필요가 없다고 합시다. 그런데 기존 배선은 그 테두리 안의 특정 위치에서 끝납니다. 그 자리에 새 cell의 입력 단자, 즉 **pin**도 있을까요? 배선을 연결하는 **router**는 각 pin의 위치를 정확히 알아야 합니다.

공개된 SKY130 high-density library에서 [inverter](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1.lef)와 [NAND](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/nand2/sky130_fd_sc_hd__nand2_1.lef)의 치수를 확인해 보세요. 둘 다 가로 1.38 µm, 세로 2.72 µm로 면적이 3.7536 µm²입니다. 아래 그림에서 두 cell을 겹쳐 놓는다고 생각해 봅시다. 테두리는 꼭 맞습니다. 입력 pin도 겹칠까요?

{% include dtco/notebook.html %}

## NAND 회로를 실제로 배치하고 연결하는 법
{: #unit-11 }

{% include dtco/diagram.html unit="11" %}

### 기존 배선은 그대로 써도 될까?

Cell을 돌리거나 뒤집지 않고 왼쪽 아래 꼭짓점을 맞춰 봅시다. Inverter의 A 왼편에 연결했던 배선이 NAND에서는 **B**에 닿을 수 있습니다. 입력을 잘못 연결한 걸까요?

원래 입력 신호를 `data`라고 부르겠습니다. 우선 `A = data`, `B = enable`로 연결합니다. Enable이 high일 때는 data도 high여야 출력과 ground 사이의 두 NMOS가 모두 켜집니다. Enable이 low일 때는 B에 연결된 NMOS가 꺼지고 PMOS가 켜져서 출력이 high가 됩니다. 두 입력을 맞바꿔도 진리표는 같습니다. 그렇다면 data 배선을 옮기는 대신 B에 그대로 연결하고 **enable을 A에 연결**해도 됩니다. 다만 배선 길이와 delay까지 같지는 않을 수 있습니다.

전기적으로 연결해야 하는 단자들과 그 사이의 배선을 통틀어 **net**이라고 합니다. Data와 enable은 서로 다른 net입니다. Data를 어느 pin에 연결할지는 바꿀 수 있어도 두 신호가 배선 일부를 공유할 수는 없습니다. 두 신호가 서로 연결돼 버리면 enable만 따로 바꿔서 쓰기를 막을 수 없으니까요.

반대로 pin 하나가 서로 이어진 여러 개의 사각형으로 표시되기도 합니다. 그림에서 세로로 긴 출력 Y를 보세요. 사각형마다 따로 연결할 필요는 없습니다. 설계 규칙을 지키면서 배선을 연결할 자리를 한 군데만 찾으면 됩니다. 이게 바로 **pin access** 문제입니다. 서로 다른 배선 층을 잇는 **via**를 놓으려면 via 자체가 들어갈 공간뿐 아니라 위아래 층의 금속이 via 둘레를 충분히 덮을 자리도 필요합니다. 옆 배선과도 일정 간격을 띄워야 합니다. 다른 곳에 배선 자리가 많이 남아도 정작 pin에 연결하지 못하는 경우가 생깁니다. [Detailed routing의 pin access 분석](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html)에서 확인하는 문제입니다.

### NAND의 두 입력을 맞바꾸면 왜 delay가 달라질까?

배선 길이가 달라질 수 있다는 건 그림만 봐도 알 수 있습니다. 또 다른 이유는 NAND **내부**에 있습니다. 회로도에서 배선을 이상적인 도체로 가정하면 한 net에 연결된 단자들의 전압은 어느 순간에나 모두 같습니다. 이때는 net 전체를 하나의 **node**로 봅니다. 어떤 단자를 서로 연결해야 하는지 적어 둔 목록이 **netlist**입니다. 뒤에서 배선 저항까지 고려할 때는 긴 배선 하나를 여러 node로 나누고 그 사이에 저항을 넣겠습니다.

[Inverter의 netlist](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1.spice)에서 A는 두 transistor의 gate에 연결됩니다. 두 소자 모두 한쪽 diffusion이 Y에 연결됩니다. 반대편 diffusion은 NMOS의 경우 ground에, PMOS의 경우 전원에 연결됩니다. 아래 그림에는 **inverter가 동작할 때의 전압을 기준으로** source(S)와 drain(D)을 표시했습니다. NMOS가 켜지면 Y의 전압은 ground 전압에 가까워지고, PMOS가 켜지면 전원 전압에 가까워집니다.

{% include dtco/diagram.html unit="11" panel="2" %}

Gate가 두 active 영역을 가로지릅니다. 각 영역에서 gate 양쪽에 source와 drain이 있습니다. Gate에 적절한 전압을 걸면 그 아래에 source와 drain을 잇는 channel이 생깁니다. 사각형은 gate나 diffusion을 배선과 잇는 contact입니다. 위에서 봤을 때 서로 다른 층의 두 선이 **겹친다고 해서 전기적으로 연결되는 건 아닙니다.**

<details markdown="1">
<summary>그런데 SKY130 파일에서는 왜 Y가 source 자리에 있을까요?</summary>

Inverter 파일에서 각 소자에 연결된 node를 순서대로 읽으면 `X0 VGND A Y VNB`, `X1 VPWR A Y VPB`입니다. [NMOS](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_pr/main/cells/nfet_01v8/sky130_fd_pr__nfet_01v8.pm3.spice)와 [PMOS](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_pr/main/cells/pfet_01v8_hvt/sky130_fd_pr__pfet_01v8_hvt.pm3.spice)의 subcircuit을 열어 보면 둘 다 단자 순서가 `d g s b`입니다. 파일에서 Y가 연결된 단자는 두 소자 모두 `d`가 아니라 `s`입니다. 맨 끝에 있는 `VNB`와 `VPB`는 각각의 body에 연결됩니다.

파일에는 단자를 어떤 순서로 연결할지 정해져 있습니다. 반면 실제로 어느 쪽에서 channel로 전자나 hole이 들어오는지는 양쪽 단자에 걸린 전압에 따라 달라집니다. Y의 전압이 ground와 전원 전압 사이에 있다고 합시다. Y가 방전될 때는 ground 쪽에서 NMOS의 channel로 전자가 들어옵니다. 반대로 Y가 충전될 때는 전원 쪽에서 PMOS의 channel로 hole이 들어옵니다. 그림에서는 이쪽을 S로 표시했습니다. 양쪽 단자의 parasitic 성분까지 같다고 볼 수는 없으므로 시뮬레이션을 재현할 때는 파일에 적힌 연결 순서를 그대로 사용하세요.

</details>

NAND의 NMOS 두 개는 직렬로 연결합니다. 두 gate 사이에 있는 diffusion 하나가 출력 쪽 NMOS의 source이자 ground 쪽 NMOS의 drain이 될 수 있습니다. 이곳은 회로 내부의 node라서 외부 배선용 pin을 따로 만들 필요도 없습니다.

병렬로 연결한 두 PMOS도 마찬가지입니다. 두 gate 사이의 diffusion을 공통 drain으로 써서 Y에 연결하고, 양쪽 바깥의 diffusion은 전원에 연결합니다. 회로도에서도 두 drain이 같은 node에 연결돼 있고, layout에서도 한곳에 모을 수 있으니 가능한 일입니다. 자리에 여유가 없다고 해서 서로 다른 net에 속한 단자끼리 diffusion을 공유할 수는 없습니다.

{% include dtco/diagram.html unit="11" panel="3" %}

아래쪽을 왼쪽부터 읽으면 출력 Y, 내부 node X, ground 순입니다. Y와 X 사이의 channel은 A가, X와 ground 사이의 channel은 B가 제어합니다. 처음에는 enable이 high이고 data가 low라고 합시다. 전압이 안정된 뒤 data를 high로 바꾸면 두 경우 모두 Y가 high에서 low로 바뀝니다. 그 직전에 X는 어떤 상태였을까요?

- **A에 enable을 연결한 경우**: B가 low인 동안에도 A 쪽 NMOS는 켜져 있으므로 Y를 통해 X가 충전될 수 있습니다. 다만 X의 전압이 올라갈수록 이 NMOS의 gate와 source 사이의 전압 차가 작아집니다. X가 전원 전압에 도달하기 전에 이미 NMOS에 흐르는 전류가 크게 줄어들 수 있습니다. B가 high로 바뀌면 Y뿐 아니라 X에 쌓인 전하도 빠져나가야 합니다.
- **B에 enable을 연결한 경우**: A가 low인 동안 X는 ground에 연결돼 있습니다. A가 high로 바뀌어 Y가 방전되기 시작할 때 X의 전압은 이미 낮습니다.

NAND의 진리표를 보면 최종 출력은 알 수 있어도 X에 처음부터 전하가 얼마나 쌓여 있었는지는 알 수 없습니다. 입력 파형도 외부 배선도 같은데 입력에 따라 delay가 달라질 수 있는 이유입니다. 어느 쪽이 얼마나 빠른지는 소자 크기와 parasitic capacitance까지 알아야 계산할 수 있습니다.

같은 그림에서 두 가지를 확인했습니다. X에서 diffusion을 공유하면 면적을 아낄 수 있고, A와 B에 연결한 신호를 맞바꾸면 X가 충전되는 과정이 달라집니다. 앞서 본 두 cell이 구체적으로 어떻게 같은 크기에 들어갔는지 확인하려면 [SKY130 inverter layout](https://skywater-pdk.readthedocs.io/en/main/contents/libraries/sky130_fd_sc_hd/cells/inv/README.html)과 [NAND layout](https://skywater-pdk.readthedocs.io/en/main/contents/libraries/sky130_fd_sc_hd/cells/nand2/README.html)을 나란히 놓고 비교해야 합니다. Pin만 그려 놓은 그림으로는 active 영역이 어디까지 이어지는지 알 수 없습니다.

### LEF에서 pin의 위치와 모양 읽기

**GDSII**에는 실제 layout을 이루는 도형과 그 계층 구조가 들어 있습니다. 반면 **LEF**에는 배치와 배선에 필요한 정보만 추려서 담습니다. Cell의 외곽선과 pin, 배선이 지나갈 수 없는 영역 등이 대표적입니다. 공정용 LEF에는 각 층의 정보와 배선 규칙도 담깁니다. 한 층에서 비어 보이는 공간이라도 다른 층에서 소자를 분리하거나, contact를 금속으로 감싸거나, 전원을 연결하거나, 옆 cell에서 배선을 끌어오는 데 필요할 수 있습니다.

앞에서 링크한 inverter LEF에서 `PIN A`를 찾아보세요. `PORT` 아래에 있는 `LAYER li1`은 cell 내부에서 짧은 배선을 연결하는 층을 가리킵니다. `RECT` 뒤의 숫자 네 개는 왼쪽 아래와 오른쪽 위 꼭짓점의 좌표입니다. **시작점과 너비, 높이를 뜻하는 수치가 아닙니다.** 따라서 A의 가로 길이는 0.650 − 0.320 = 0.330 µm이고, 세로 길이는 1.315 − 1.075 = 0.240 µm입니다. MOSFET의 channel 크기가 아니라 cell 외부에서 배선을 연결할 수 있는 도체의 크기입니다.

같은 방법으로 `PIN Y`도 찾아보세요. 이쪽은 한 port에 사각형이 세 개 있습니다. 가운데가 잘록해서 위쪽보다 배선을 연결할 수 있는 가로 범위가 작습니다. 사각형 세 개를 한꺼번에 감싸는 큰 사각형 하나로 바꿔 그리면 실제로는 금속이 없는 자리에도 배선을 연결할 수 있는 것처럼 보입니다.

두 cell의 파일에서 각각 `VGND`와 `VPWR`를 찾아보세요. `met1`의 사각형을 보면 됩니다. `li1`에 있는 작은 도형과 구별하세요. Ground rail의 y 좌표는 −0.240에서 0.240 µm까지, 전원 rail은 2.480에서 2.960 µm까지입니다. 두 rail의 중심선은 각각 cell의 아래쪽 경계인 0과 위쪽 경계인 2.720 µm에 놓입니다. 두 cell을 같은 방향으로 놓으면 신호용 pin 위치는 달라도 전원 배선은 맞아떨어집니다.

[SKY130 HD의 공정용 LEF](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/platforms/sky130hd/lef/sky130_fd_sc_hd.tlef)에서 두 가지를 더 확인할 수 있습니다. `SITE unithd`의 폭이 0.46 µm이므로 cell 하나가 차지하는 자리는 $1.38/0.46=3$칸입니다. `LAYER met1`을 보면 수평 배선의 pitch는 0.34 µm입니다. Cell 높이는 이 간격의 $2.72/0.34=8$배입니다. 전원 배선이 이미 이 층의 일부를 차지하고 있으니 신호선 여덟 가닥을 모두 쓸 수 있다는 뜻은 아닙니다.

아래 실험에서는 배선을 연결하는 데 필요한 자리를 정사각형으로 표시했습니다. 기존 배선을 그대로 쓰려면 정사각형 전체가 원래의 입력 pin 안에 들어가고, 같은 위치에서 새 cell의 입력 pin 하나에도 온전히 들어가야 합니다. 실제 공정의 via 규칙까지 적용하지는 않습니다. 한 변의 길이를 0.08 µm로 두고 중심을 0.350, 0.375, 0.450 µm로 차례로 옮겨 보세요. 어디에 놓으면 cell을 교체해도 같은 자리에 연결할 수 있을까요?

{% include dtco/experiment.html lab="11" %}

<details markdown="1">
<summary>연습: 한 변이 0.08 µm인 사각형의 중심을 어디에 두면 될까요?</summary>

중심을 y = 1.200 µm에 놓으면 세로로는 INV.A와 NAND.B에 모두 들어갑니다. 사각형은 중심에서 좌우로 0.040 µm씩 차지하므로 각 pin의 왼쪽 경계 좌표에는 이 값을 더하고 오른쪽 경계 좌표에서는 빼면 됩니다. 중심을 놓을 수 있는 구간은 INV.A에서 [0.360, 0.610] µm, NAND.B에서 [0.135, 0.390] µm입니다. 두 구간이 겹치는 [0.360, 0.390] µm의 폭은 0.030 µm밖에 안 됩니다. Router가 정해진 격자점에만 배선을 연결할 수 있다면, 두 pin이 겹쳐도 그 안에 격자점이 하나도 없을 수 있습니다. 위 실험에서 x = 0.375 µm로 맞춘 뒤 두 구간이 겹치는 곳을 살짝 벗어나 보세요.

이번에는 배선을 연결할 수 있는 x 좌표가 0.300, 0.350, 0.400 µm처럼 일정한 간격으로 정해져 있다고 합시다. 두 pin이 겹치는 구간은 있지만 그 안에 **격자점이 하나도 없습니다**. 0.350 µm에서는 정사각형이 inverter pin의 왼쪽 끝을 벗어나고, 0.400 µm에서는 NAND pin의 오른쪽 끝을 벗어납니다. 격자 간격은 임의로 정했지만 도형이 겹친다고 바로 배선을 연결할 수는 없는 이유를 알 수 있습니다.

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

### Transistor를 하나 없애면 그만큼 자리가 날까?

Pin과 전원 배선은 그대로 두고 cell 경계에 적용하는 규칙도 그대로 둔 채 transistor 하나를 줄였다고 합시다. 그러면 cell 면적도 줄어들까요? 실제로 가로 길이를 site 하나만큼 줄였다면 전체 block도 작아질까요?

<details markdown="1">
<summary>Cell과 block의 면적이 그대로일 수 있는 두 가지 이유</summary>

Cell의 경계를 적어도 site 하나만큼 옮길 수 있어야 배치 면적이 줄어듭니다. 옆 cell의 active 영역과 분리하는 **diffusion break** 때문에 기존 경계를 유지해야 할 수도 있습니다. 한 줄에서 site 하나를 아꼈더라도 다른 줄이 더 길거나, 큰 메모리 회로인 macro가 있거나, 배선 공간이 부족하면 block 외곽선은 그대로입니다. 대신 비어 있는 자리에 다른 cell을 배치할 여유가 생깁니다.

</details>

쓰기 요청 회로에서는 기존 inverter 자리에 NAND가 들어갑니다. 두 cell의 입력 pin이 겹치는 자리에 설계 규칙에 맞게 연결할 수 있다면 data 배선 끝도 옮길 필요가 없습니다. 그래도 enable을 새로 연결하고 Y에서 메모리까지 배선을 이어야 합니다. 다음 공정에서 cell 높이를 줄이자는 제안이 들어오면 이런 배선 자리가 남는지부터 확인해야 합니다.

## Cell 높이와 면적의 관계
{: #unit-12 }

쓰기 요청을 보내는 NAND의 높이를 줄이면서 신호용 pin 세 곳에 모두 배선을 연결할 수 있을까요? 앞의 SKY130과는 별개로, 새 공정에서 쓸 cell을 설계한다고 합시다. 현재 설계는 가로로 네 열, 세로로 배선 간격의 여섯 배를 차지합니다. 높이를 배선 간격의 다섯 배로 줄이는 게 목표입니다. 가로 네 열을 유지한다면 NAND 하나당 배선 한 줄이 지나갈 만큼의 공간을 아낄 수 있습니다. 그런데 높이를 줄이면 배선이 서로 비켜 갈 자리도 줄어듭니다. 가로 네 열로도 충분할까요?

같은 NAND를 두 가지로 배치해 봅니다. 한쪽은 네 열 안에 모든 pin을 연결할 수 있습니다. 다른 쪽은 입력 pin을 피해서 배선을 놓으려면 출력 pin을 오른쪽으로 한 열 옮겨야 합니다. 그림의 보라색 띠가 그만큼 추가로 필요한 자리입니다. 세로 길이를 줄인 비율과 가로 길이가 늘어난 비율 중 어느 쪽이 더 클까요?

{% include dtco/diagram.html unit="12" %}

### Cell의 가로와 세로는 서로 다른 간격으로 정합니다

**Routing track**은 특정 금속층에 배선을 그릴 때 배선의 중심이 놓일 수 있는 선입니다. 수평선을 24 nm 간격으로 여러 개 그려 보세요. 선 사이의 간격이 이 층의 **metal pitch**입니다. Cell 한 줄의 높이가 세로로 여섯 칸이면 144 nm, 다섯 칸이면 120 nm입니다. 여기서 track 수는 높이를 pitch 단위로 표시한 값이지, 자유롭게 쓸 수 있는 배선 수가 아닙니다. 전원 배선과 cell 내부 연결이 어디를 차지하는지, 배선 격자가 cell 경계에서 얼마나 떨어져 있는지에 따라 실제로 쓸 수 있는 자리가 달라집니다.

이번에는 가로 방향을 보세요. 전류가 흐르는 방향으로 잰 gate 길이도 고려해야 하고, 이웃한 gate 사이에는 간격을 두고 diffusion에 연결할 contact도 넣어야 합니다. 이 구조가 반복되는 간격이 **contacted gate pitch**입니다. Contacted poly pitch의 약자인 **CPP**라고도 부릅니다. Channel 길이와는 다른 값입니다. CPP가 48 nm라면 네 열의 폭은 192 nm입니다.

이 예에서 한 열의 폭은 CPP와 같습니다. Cell 내부를 이렇게 나눈 것이지, cell을 배치할 때 쓰는 site의 폭이 항상 CPP와 같다는 뜻은 아닙니다. 새로 필요한 열 수를 $N_{\rm new}$라고 하겠습니다. Metal pitch와 CPP가 그대로라면 두 면적의 비를 구할 때 두 pitch가 모두 약분됩니다.

$$
\frac{A_{\rm new}}{A_{\rm old}}
=\frac{5}{6}\times\frac{N_{\rm new}}{4}.
$$

네 열이면 면적이 육분의 일 줄어듭니다. 그런데 한 열만 더 써도 가로 길이가 사분의 일 늘어납니다. 면적은 $240\times120=28{,}800$ nm²로, 원래의 $192\times144=27{,}648$ nm²보다 **4.17% 더 큽니다**. 여기서는 열을 정수 단위로만 늘리거나 줄일 수 있다고 가정했습니다. 실제로는 site와 cell 경계에 관한 규칙도 지켜야 합니다.

배선 하나 때문에 왜 한 열씩이나 더 필요할까요? Y에 연결하려는 track에 입력용 via가 있고, 그 주위는 비워 둬야 한다고 합시다. 다른 층으로 올라갔다가 내려오면 이 자리를 피할 수 있지만, 그러려면 via 두 개를 더 놓을 자리가 필요합니다. (b)에서는 입력은 그대로 두고 **출력 Y에 배선을 연결할 위치**를 오른쪽으로 한 열 옮겼습니다. Transistor를 추가하지 않아도 배선 때문에 cell이 더 넓어진 겁니다.

먼저 5 track에 4열로 설정한 다음, 열 수만 5열로 바꿔 보세요. 여기서 gate pitch를 46 nm로 줄이면 기존 cell과 면적이 거의 같아집니다. 화면에서는 둘 다 쉽게 바꿀 수 있지만 실제로는 다릅니다. Layout 설계자가 소자 배치를 바꿔 네 열에 배선을 다 넣을 방법을 찾을 수도 있습니다. 반면 공정에서 허용하는 최소 pitch가 48 nm라면 그보다 더 촘촘히 gate를 배치할 수는 없습니다. 그러려면 공정 규칙부터 달라져야 합니다.

{% include dtco/experiment.html lab="12" %}

열 수를 그대로 두고 CPP를 줄이면 가로 길이를 줄일 수 있습니다. 다만 CPP를 어떻게 줄였는지가 중요합니다. Gate 길이는 그대로인데 contact에 쓸 공간을 줄였다면 contact resistance가 커질 수 있습니다. Gate에 도체가 더 가까워지면 parasitic capacitance가 늘 수도 있습니다. 재료나 모양을 바꾸면 결과도 달라집니다. CPP를 몇 nm 줄였다는 정보만으로는 delay가 얼마나 바뀔지 계산할 수 없습니다.

<details markdown="1">
<summary>Gate pitch를 조금만 줄여도 contact resistance가 크게 달라질 수 있는 이유</summary>

한 gate의 중심에서 다음 gate의 중심까지 단면을 잘라 봅시다. 양 끝에서 gate가 차지하는 길이를 절반씩 더하면 16 nm, 반드시 띄워야 하는 간격도 합해서 16 nm라고 하죠. Pitch가 48 nm이면 contact에 쓸 수 있는 폭이 16 nm입니다. Pitch를 46 nm로 줄이면 14 nm가 남습니다. Pitch는 약 4% 줄었는데 contact의 폭은 12.5%나 줄었습니다.

면적이 $A$이고 전압과 전류가 비례하는 ohmic contact를 생각해 보세요. 계면 전체에 전류가 고르게 흐른다고 가정하겠습니다. 저항에 면적을 곱한 값을 specific contact resistivity $\rho_c$라고 합니다. 계면 양쪽의 전압 차가 $V$일 때 이 모델에서 전류 밀도는 $V/\rho_c$입니다. 여기에 면적을 곱하면 전류를 구할 수 있으므로 계면의 저항은 $R_c=\rho_c/A$가 됩니다. 위에서 계산한 폭만 달라진다면 저항은 $16/14\approx1.14$배가 됩니다. 실제로는 전류가 일부에 몰리거나 반도체 내부에서 contact까지 가는 경로에 저항이 있고, contact 공정 자체가 달라질 수도 있습니다. 계산한 비율은 어디까지나 **계면 하나의 저항**에 대한 값입니다. Transistor 전체의 저항이나 delay가 이만큼 커진다는 뜻은 아닙니다. 전류가 고르게 흐르지 않는 경우와 비교하려면 [논문의 Figure 5a에 나온 contact 모델](https://iopscience.iop.org/article/10.1149/2.0131611jss)을 참고하세요.

</details>

### Cell 높이를 줄이면 channel이 들어갈 공간도 줄어들까?

배선 문제는 해결했다고 합시다. 이번에는 전류를 공급할 PMOS와 NMOS가 들어갈 자리를 봅시다. Wafer 표면에서 각 소자가 차지하는 면적을 줄이면서도 gate가 감싸는 channel의 둘레는 그대로 유지할 수 있을까요?

전류가 흐르는 방향에 수직으로 channel을 잘라 단면을 봅니다. FinFET에서는 gate가 fin의 윗면과 양쪽 옆면을 감쌉니다. Fin을 하나 더 넣으면 gate가 감싸는 둘레가 길어지지만 옆에 자리도 하나 더 필요합니다. **Gate-all-around nanosheet**에서는 한 transistor의 channel을 같은 자리에 여러 층으로 쌓고 gate가 각 sheet를 감쌉니다. 먼저 (a)와 (b)에서 gate가 channel을 어떻게 감싸는지 비교해 보세요. (c)와 (d)에서는 nFET과 pFET을 나란히 놓을 때와 위아래로 쌓을 때 어떤 차이가 있는지 볼 수 있습니다.

{% include dtco/diagram.html unit="12" panel="2" %}

**(b)에 있는 transistor 하나**를 봅시다. Gate가 직사각형 sheet의 네 면을 모두 감쌉니다. Sheet가 $N$장이고 한 장의 폭이 $w$, 두께가 $t$이면 gate가 감싸는 둘레의 합은 대략 다음과 같습니다.

$$
W_{\rm geom}=2N(w+t).
$$

반면 (c)의 forksheet에서는 한쪽 면이 gate 대신 절연벽에 닿습니다. 위 식을 그대로 쓰면 gate가 감싸는 길이를 실제보다 길게 잡게 됩니다.

다시 (b)의 gate-all-around 구조에서 계산해 봅시다. 폭 24 nm, 두께 5 nm인 sheet 세 장의 둘레를 합하면 174 nm입니다. Layout 때문에 폭을 18 nm까지만 쓸 수 있다면 세 장일 때 138 nm, 네 장일 때 184 nm입니다. 이 숫자는 gate가 감싸는 면을 따라 잰 길이입니다. 네 장을 쓴 소자에서 전류가 더 많이 흐른다는 뜻은 아닙니다. 표면에 따라 mobility가 다를 수 있고, contact를 통해 네 장 모두에 전류를 공급해야 합니다. Gate 면적이 커지면 충전할 전하량도 늘어납니다.

몇 장을 쌓을지는 대개 공정에서 정합니다. Layout 설계자가 cell마다 자유롭게 고를 수 있는 값이 아닙니다. Sheet의 폭을 늘리려 해도 짝을 이루는 다른 소자와 절연 영역, contact, 배선이 들어갈 자리는 남겨야 합니다. [Imec의 nanosheet 공정 소개](https://www.imec-int.com/en/articles/entering-nanosheet-transistor-era-0)에서 실제 제작 과정을 볼 수 있습니다.

### 높이를 24 nm 줄이려면 어디서 공간을 확보해야 할까?

Cell 높이와 sheet를 쌓은 높이는 서로 다른 방향으로 잽니다. Cell을 위에서 본 그림에서는 한 줄의 높이를 세로로 쟀습니다. 단면도에서는 같은 거리를 가로로 잽니다. 단면도에서 위쪽은 wafer 표면에서 수직으로 올라가는 방향입니다. 이 방향으로 sheet를 더 쌓아도 배치할 때 cell 한 줄이 차지하는 높이는 달라지지 않습니다.

{% include dtco/diagram.html unit="12" panel="3" %}

높이를 줄인 cell에 두 종류의 transistor를 넣어 봅시다. 두 channel과 그 사이의 간격을 제외한 나머지 구조에 양쪽 끝에서 각각 36 nm씩 할당했다고 하죠. 폭이 24 nm인 channel 두 개를 24 nm 간격으로 놓으면 144 nm에 꼭 맞습니다. 높이를 120 nm로 줄이면 양 끝을 빼고 48 nm만 남습니다. 원래 폭대로 channel 두 개를 넣으면 **두 소자 사이에 간격이 전혀 없습니다.**

계산상으로는 간격을 12 nm로 줄이고 각 channel의 폭을 18 nm로 줄이면 됩니다. 가운데에서 12 nm, 양쪽에서 각각 6 nm씩 확보한 셈입니다. 앞서 sheet 둘레를 계산할 때 두 번째로 쓴 폭이 이렇게 나옵니다. 이제 공정 쪽에 확인할 내용도 구체적입니다. 이 간격으로 두 소자를 절연하고 gate와 contact까지 만들 수 있을까요? 불가능하다면 다른 부분에서 공간을 더 확보해야 합니다. 그림의 숫자는 공간을 나눠 본 예이지 실제 공정의 설계 규칙은 아닙니다.

### Forksheet, CFET, backside power delivery는 각각 어떤 문제를 풀까?

폭 18 nm인 channel 두 개는 들어가는데 그 사이를 12 nm만 띄워서는 절연이 어렵다고 합시다. **Inner-wall forksheet**는 p형과 n형 소자 사이에 절연벽을 세웁니다. 벽에 맞닿은 면에는 gate가 없는 대신 두 소자를 더 가깝게 놓을 수 있습니다. 이렇게 얻은 공간을 활용해 channel 폭을 늘리거나 cell 높이를 줄일 수 있습니다. 둘 다 하려면 그만큼 공간도 나눠 써야 합니다. [Forksheet와 CFET의 초기 구조](https://www.imec-int.com/en/imec-magazine/imec-magazine-december-2019/scaling-cmos-beyond-finfets-from-nanosheets-and-forksheets-to-cfets)를 비교해 보세요.

**Complementary FET**, 즉 **CFET**은 p형과 n형 소자를 위아래로 쌓습니다. 소자 하나에 흐르는 전류는 그대로여도 두 소자가 한 자리를 쓰므로 면적을 줄일 여지가 있습니다. 다만 아래쪽 소자에도 contact가 닿아야 합니다. 위쪽 소자를 돌아가거나 적층 구조를 관통할 경로가 필요합니다. Gate 연결, 층간 절연, 두 층의 위치를 맞추는 데 필요한 여유 공간까지 고려하면 실제로 줄일 수 있는 면적은 더 작습니다. [Imec의 monolithic CFET 공정](https://www.imec-int.com/en/articles/towards-process-flow-monolithic-cfet-transistor-architectures)에서 두 소자의 단자를 어떻게 연결하는지 확인할 수 있습니다.

두 소자는 다 들어가는데 전원 배선에 가로막혀 Y를 연결할 수 없다면 어떨까요? [Backside power delivery](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study)는 wafer 뒷면에서 수직으로 전원을 공급합니다. 앞면에 있던 전원 배선을 옮기면 channel 구조를 바꾸지 않고도 신호 배선을 놓을 수 있습니다. 다만 앞뒤를 연결할 공간은 여전히 필요하고 연결부에도 저항이 있습니다.

두 layout을 떠올려 보세요. 첫 번째는 **신호 배선을 전부 걷어 내도** 두 소자를 절연할 자리가 부족합니다. 두 번째는 소자를 배치하고 나니 Y까지 배선을 놓을 자리가 없습니다. 전원 배선을 옮겨서 두 번째 문제를 해결하더라도 첫 번째 문제는 그대로일 수 있습니다. 어떤 공정 기술을 도입할지 정하려면 기존 layout에서 어느 부분이 문제가 됐는지부터 구체적으로 확인해야 합니다.

<details markdown="1">
<summary>면적을 줄이면서 최대 몇 열까지 쓸 수 있을까?</summary>

Pitch가 같다면 새 면적과 기존 면적의 비는 track 수의 비에 열 수의 비를 곱한 값입니다. 다섯 track에서 면적을 조금이라도 줄이려면 열 수가 $4\times6/5=4.8$보다 작아야 합니다. 따라서 최대 네 열까지 쓸 수 있습니다.

```python
from math import isclose

def area(tracks, columns, mp=24, cpp=48):
    return tracks * mp * columns * cpp  # nm²

ref = area(6, 4)
for cols in (4, 5):
    candidate = area(5, cols)
    print(candidate, f"{100*(candidate/ref-1):+.2f}%")
assert isclose(area(5, 5) / ref, 25/24)
assert [2*n*(w+5) for n, w in [(3,24), (3,18), (4,18)]] == [174,138,184]
```

</details>

### 꼭 다섯 열을 써야 한다면?

Metal pitch는 그대로 둡니다. 원래 면적과 같아지려면 CPP가 얼마여야 할까요? 설계를 바꾸기 전에 소자 팀에 어떤 자료를 요청하면 좋을까요?

<details markdown="1">
<summary>필요한 pitch를 구한 뒤, 추가로 확인할 항목 정하기</summary>

27,648 nm²를 새 높이 120 nm로 나누고 다시 다섯 열로 나누면 CPP가 46.08 nm일 때 면적이 같습니다. **다섯 열로 공정 규칙을 지킬 수 있다면** 이보다 CPP가 작을 때 면적도 줄어듭니다. 각 pin까지 실제로 배선을 연결할 수 있는 layout과 contact 및 배선의 parasitic 성분을 추출한 결과를 요청하세요. 입력 파형과 출력 load를 같게 두고 timing도 비교해야 합니다. Block에서 면적을 얼마나 줄일 수 있는지 판단하려면 대표적인 cell들을 나란히 배치해 배선까지 해 봐야 합니다.

</details>

쓰기 요청 회로에는 다른 방법도 있습니다. 네 열로 만든 cell을 그대로 쓰고 Y에서 나오는 배선을 cell 바깥의 다른 track으로 돌리는 겁니다. 한 열을 아끼는 대신 메모리까지 배선이 길어집니다. Transistor의 구동 능력을 높이면 길어진 배선 때문에 늦어진 만큼을 만회할 수 있을까요?

## 배선 저항과 capacitance로 delay 구하기
{: #unit-13 }

NAND 출력 Y에서 메모리 입력까지 배선을 곧장 연결하면 길이가 100 µm이고 배선 자체의 capacitance가 20 fF라고 합시다. 메모리의 입력 capacitance는 5 fF입니다. 네 열짜리 cell을 쓰려고 배선을 다른 곳으로 돌렸더니 길이가 120 µm로 늘었습니다. 이전만큼 빨리 신호를 보내려면 구동 능력을 얼마나 높여야 할까요? 여기서 배선 길이는 **block 안에서 두 회로를 연결하는 전체 길이**입니다. Cell 안에서 한 열을 줄인다고 해서 늘어날 배선 길이까지 정해지는 건 아닙니다.

쓰기 요청은 **active low**입니다. Y의 전압이 내려가면 쓰기를 요청하고, 다시 올라가면 요청을 해제합니다. 아래 회로에서는 배선을 곧장 연결했을 때 **요청을 해제하는 순간**을 봅니다. 반대로 쓰기를 요청할 때는 pull-down 쪽으로 배선이 방전됩니다. 이때의 저항은 충전할 때의 pull-up 저항과 다를 수 있습니다.

{% include dtco/diagram.html unit="13" panel="4" %}

Y에서 신호를 보내는 회로를 **driver**, 반대편에서 받는 회로를 **receiver**라고 합니다. 이 모델에서 입력 capacitance가 5 fF라면 입력 전압이 1 V 오를 때마다 5 fC의 전하를 공급해야 합니다. 배선과 주변 도체도 capacitor를 이룹니다. 배선과 receiver의 전압을 모두 1 V 올리려면 driver가 총 25 fC의 전하를 공급해야 합니다. Y에 25 fF짜리 capacitor 하나만 달아도 전하량은 정확하게 맞습니다. 배선 저항을 무시해도 된다면 충전하는 내내 양 끝의 전압이 같으니 이렇게 계산해도 신호가 도착하는 시각을 알 수 있습니다. 배선에 저항이 있으면 무엇이 달라질까요?

배선 한가운데에 선을 하나 그어 보세요. Driver 쪽 절반을 충전하는 전류는 이 선을 지날 필요가 없지만 receiver를 충전하는 전류는 반드시 지나야 합니다. Y에 capacitor 하나만 달면 그 지점의 저항도, Y에서 receiver까지 나머지 구간의 저항도 전부 무시하게 됩니다.

{% include dtco/diagram.html unit="13" %}

### Contact resistance는 어디에 넣어야 할까?

Transistor를 만드는 공정이 **front end of line**(FEOL)입니다. **Middle of line**(MOL)에서는 소자의 단자를 가까운 배선에 연결하고, **back end of line**(BEOL)에서는 더 먼 곳까지 연결할 수 있도록 여러 층의 금속 배선과 via를 만듭니다. 어느 공정에 해당하는지 알면 문제가 생긴 위치를 짐작할 수 있습니다. 다만 공정 이름만으로는 사용 중인 transistor 모델이 어디까지 포함하는지 알 수 없습니다.

예를 들어 측정한 on-state 저항에 drain contact의 저항 40 Ω이 포함돼 있다고 합시다. 이 측정값 전체에 맞춰 transistor 모델을 만든 뒤 layout에서 추출한 40 Ω을 또 더하면 같은 전압 강하를 두 번 계산합니다. 모델의 단자를 contact 앞에 둘지 뒤에 둘지 먼저 정해야 하는 이유입니다. Gate overlap이나 gate 가장자리에서 주변 도체로 퍼지는 전기장에 의한 capacitance도 마찬가지입니다.

소자 시뮬레이션에는 필요에 따라 contact와 주변 도체를 포함할 수 있습니다. 한편 **parasitic extraction**(PEX)은 layout의 모양과 재료 특성으로 resistance와 capacitance를 추정하는 과정입니다. 전자기장을 직접 계산하는 field solver의 결과에 맞춰 둔 규칙을 쓰기도 합니다. [OpenRCX](https://openroad.readthedocs.io/en/latest/main/openroad/rcx/README.html)는 배선의 모양과 주변 배선의 위치 등을 고려해 배선과 ground 사이의 capacitance와 배선 사이의 coupling capacitance, 배선 저항을 추정합니다. 두 결과를 연결하려면 각 모델에 어느 부분까지 들어갔는지 먼저 확인해야 합니다.

{% include dtco/diagram.html unit="13" panel="5" %}

TCAD에서 contact를 포함해 단자 T까지 계산했다고 합시다. 그 단자에서 얻은 값에 compact model을 그대로 맞추면 contact의 전압 강하도 모델에 들어갑니다. 반대로 모델의 단자를 B에 두려면 fitting에 쓸 값에서 contact의 전압 강하를 빼고, layout에서 추출한 회로에 contact 저항을 넣어야 합니다. Contact를 저항 하나로 나타내면 전류가 100 µA일 때 전압 강하는 어느 쪽이든 $100\,\mu\mathrm A\times40\,\Omega=4\,\mathrm{mV}$입니다. 이 값을 한 번만 반영해야 합니다.

### Driver에 가까울수록 같은 저항이라도 영향이 큰 이유

켜진 transistor를 이상적인 step 전압원과 그 뒤에 직렬로 연결한 일정한 저항 $R_d$로 바꿔 봅시다. 배선 시작점에 직렬로 붙는 contact resistance도 $R_d$에 포함합니다. 균일한 배선의 길이를 $L$, 단위 길이당 저항을 $r$, 단위 길이당 ground capacitance를 $c$, receiver의 capacitance를 $C_L$이라고 하겠습니다. 처음에는 모든 capacitor가 방전돼 있다고 가정합니다. Inductance와 중간 분기, 주변 신호의 영향은 무시합니다.

메모리는 Y가 low일 때 쓰기 요청을 받습니다. 지금 계산할 건 요청이 **끝날 때**, 즉 Y의 전압이 올라갈 때입니다. Receiver의 전압이 최종값의 절반에 도달하는 시각을 구하려면 시간에 따른 전압 파형을 알아야 합니다. 대신 전압이 처음부터 단번에 최종값까지 올라갔다면 어땠을지 생각해 봅시다. 이때의 전압을 기준으로 실제 전압이 얼마나 뒤처지는지 비교할 수 있습니다.

Receiver 전압 $v(t)$를 최종 전압 $V$로 나누면 기준선과 $v(t)/V$의 차이는 처음에 1이다가 서서히 사라집니다. 이번에는 전압이 10 ps 동안 그대로 있다가 단번에 최종값까지 올라간다고 해 봅시다. 기준선과 파형 사이에 높이 1, 폭 10 ps인 직사각형이 생깁니다. **몇 ps를 기다렸다가 전압이 올라가야 이 직사각형의 면적이 실제 파형에서 구한 면적과 같아질까요?**

직사각형의 높이가 1이므로 기다린 시간은 기준선과 실제 파형 사이의 면적과 같습니다. 전압을 최종값으로 나눴으니 면적의 단위도 시간입니다. 이 RC 배선에서는 그 시간이 [Elmore first moment](https://doi.org/10.1063/1.1697872)입니다.

$$
\begin{aligned}
\tau_E&=R_d(C_L+cL)\\
&\quad+rLC_L+\tfrac12rcL^2.
\end{aligned}
$$

왼쪽부터 각 항을 읽어 보면 **저항마다 그 저항을 거쳐 충전할 capacitance를 곱한다**는 공통점이 있습니다. Driver는 모든 capacitor를 충전합니다. Receiver를 충전할 전하는 배선 전체를 지나야 하지만 배선 자체를 충전할 전하는 평균적으로 배선 길이의 절반만 지나면 됩니다. 그래서 마지막 항에 절반이 곱해집니다.

배선 길이를 두 배로 늘리면 배선의 저항과 capacitance가 각각 두 배가 됩니다. 따라서 두 값을 곱하는 마지막 항만 길이의 제곱에 비례합니다. 어느 항에도 기준 전압은 나오지 않습니다. 그래프의 면적을 구한 것이지 신호가 특정 전압을 지나는 시각을 구한 게 아니기 때문입니다.

<details markdown="1">
<summary>전압을 적분하면 왜 전하량으로 설명할 수 있을까?</summary>

매 순간 전압원의 전압과 배선 끝 전압의 차이는 경로에 있는 각 저항의 전압 강하를 모두 더한 값입니다. 저항 하나에 걸리는 전압 $R i(t)$를 시간에 대해 적분해 보세요. 전류의 적분은 그 저항을 통과한 전하량입니다. 처음에 모든 capacitor가 방전돼 있었다면 이 전하량은 저항 뒤쪽에 연결된 capacitance의 합에 최종 전압을 곱한 값입니다. 따라서 전압 강하의 적분을 최종 전압으로 나누면 저항과 capacitance의 곱, 즉 시간이 남습니다.

배선 시작점에서 $x$만큼 떨어진 곳의 미소 저항 $r\,dx$를 지나는 전류는 $C_L+c(L-x)$를 충전합니다. 배선 전체에 대해 더하면 다음 두 항을 얻습니다.

$$
\begin{aligned}
&\int_0^L r[C_L+c(L-x)]\,dx\\
&\quad=rLC_L+\frac{rcL^2}{2}.
\end{aligned}
$$

전압이 하나의 지수함수에 따라 변한다면 초깃값과 최종값의 중간에 도달하는 시간은 $\ln(2)\tau_E$입니다. 하지만 배선을 여러 RC 구간으로 나누면 충전 속도가 서로 다른 성분이 섞여 이 관계가 일반적으로 성립하지 않습니다.

[Gupta 등의 RC tree 분석](https://www.cecs.uci.edu/~papers/compendium94-03/papers/1995/dac95/pdffiles/21_2.pdf)에서는 이 차이를 평균과 중앙값으로 설명합니다. 정규화한 impulse response를 시간에 대한 확률분포로 보면 Elmore delay는 이 분포의 평균입니다. Step 입력에 대한 출력 전압은 impulse response를 적분한 값에 비례하므로 전체 면적의 절반이 쌓이는 시각, 즉 중앙값에서 최종 전압의 50%에 도달합니다. 이때 Elmore delay는 50% 도달 시간의 상한입니다.

</details>

### 배선 길이로 세 항을 계산해 보면

$R_d=400$ Ω, $r=2$ Ω/µm, $c=0.2$ fF/µm, $C_L=5$ fF로 두겠습니다. 배선 길이가 100 µm이면 배선 자체의 저항은 200 Ω이고 capacitance는 20 fF입니다. Ω과 fF를 곱하면 fs가 되므로 1,000으로 나누면 ps입니다.

| 저항 | 이 저항을 거쳐 충전할 부분 | Moment |
|:--|:--|--:|
| Driver: 400 Ω | 전체 25 fF | 10 ps |
| 배선 전체: 200 Ω | Receiver: 5 fF | 1 ps |
| 배선 저항의 절반: 100 Ω | 배선에 분포한 20 fF | 2 ps |

아래 두 줄은 **어디에 쌓일 전하인지**에 따라 나눠 계산한 결과입니다. 배선 저항 두 개가 직렬로 연결돼 있다는 뜻이 아닙니다. 세 항을 더하면 13 ps입니다. 배선 길이를 두 배로 늘리면 각각 18, 2, 8 ps로 합은 28 ps입니다. 네 배로 늘지는 않습니다.

미적분을 쓰지 않고도 배선에 분포한 capacitance의 영향을 계산할 수 있습니다. 앞의 회로도처럼 배선을 네 구간으로 나누면 한 구간은 길이가 25 µm이고 저항은 50 Ω입니다. 각 구간 끝에 5 fF를 모아 놓았습니다. 첫 번째 배선 저항 오른쪽에는 이런 capacitor가 네 개 있고 5 fF짜리 receiver도 있습니다. 두 번째 저항 오른쪽에는 세 개와 receiver가 남습니다. 끝까지 세어 보면 각 저항을 거쳐 충전해야 할 capacitance는 차례로 25, 20, 15, 10 fF입니다. 따라서 이 회로에서 배선 저항 때문에 늘어나는 시간은 다음과 같습니다.

$$
\frac{50(25+20+15+10)}{1000}
=3.5\ \mathrm{ps}.
$$

단위를 ps로 맞춘 값입니다. 여기에 driver의 10 ps를 더하면 13.5 ps입니다. 아까 계산한 13 ps와 왜 다를까요?

{% include dtco/diagram.html unit="13" panel="2" %}

계단 모양으로 근사한 회로에서는 각 구간을 충전하려면 그 끝까지 전류가 흘러야 합니다. 실제로 균일한 배선이라면 구간 전체에 걸쳐 전하가 쌓입니다. 구간마다 한가운데를 기준으로 오른쪽에 남은 capacitance를 세어 보면 차례로 22.5, 17.5, 12.5, 7.5 fF입니다. 합이 60 fF이므로 배선 저항 때문에 늘어나는 시간은 $50\times60/1000=3$ ps입니다. 직선 아래 면적을 구할 때는 구간 한가운데의 높이로 직사각형을 그리면 한쪽에서 모자란 삼각형과 반대쪽에서 남는 삼각형의 크기가 같습니다. 그래서 이 방법으로 균일한 배선의 **moment**를 정확히 계산할 수 있습니다. Capacitor 네 개로 실제 파형까지 똑같이 재현할 수 있다는 뜻은 아닙니다.

<details markdown="1">
<summary>반대로 25 fF를 전부 배선 끝에 놓으면 어떨까요?</summary>

이번에는 모든 전하가 배선 저항 200 Ω을 전부 거쳐야 합니다. 계산하면 $(400+200)\times25/1000=15$ ps입니다. 양 끝에 놓았을 때의 결과인 10 ps와 15 ps를 평균한 12.5 ps도 정답은 아닙니다. 그렇게 계산하면 receiver까지 배선 한가운데로 옮긴 셈입니다. 여기에서 한가운데에 놓고 계산해도 되는 건 배선 전체에 분포한 20 fF뿐입니다.

</details>

### Driver를 바꾸면 배선이 길어져서 생긴 손해를 만회할 수 있을까?

먼저 배선 길이를 100 µm, driver 저항을 400 Ω, 배선 저항을 2 Ω/µm로 맞추고 첫 번째 막대 위에 표시된 합계를 확인해 보세요. Driver 저항과 **단위 길이당** 배선 저항은 그대로 두고 배선 길이만 120 µm로 늘려 보세요. 이번에는 driver 저항을 320 Ω으로 낮춥니다. 저항을 20% 줄였는데, 처음만큼 빨라졌을까요?

{% include dtco/experiment.html lab="13" %}

120 µm에서는 전체 load가 29 fF입니다. Driver를 바꾸기 전 첫 번째 막대에서 파란색은 driver에 해당하는 11.60 ps, 주황색은 배선에 해당하는 4.08 ps입니다. Driver 저항을 줄이면 파란색 부분만 9.28 ps로 줄어듭니다. 합은 **13.36 ps**입니다. Driver를 바꾼 뒤에도 moment가 원래의 13 ps보다 0.36 ps 큽니다.

같은 두 NAND를 면적 한도 27,648 nm² 안에서 비교해 봅시다. 두 cell 모두 네 열을 쓰고 receiver와 전압, 이상적인 step 입력은 같습니다. 소자의 구동 능력이 좋아져서 pull-up 저항이 400에서 320 Ω으로 줄고, 나머지 cell 내부의 parasitic 성분은 그대로라고 가정합니다. 이 저항은 sheet 폭에서 계산한 값이 아닙니다.

| 요청 해제 조건 | 여섯 track | 다섯 track |
|:--|--:|--:|
| 면적 (nm²) | 27,648 | 23,040 |
| 5 fF receiver만 연결한 moment (ps) | 2.00 | 1.60 |
| Pin까지 연결 가능한 배선 길이 (µm) | 100 | 120 |
| 배선 후 moment (ps) | 13.00 | 13.36 |

Cell만 비교하면 작은 쪽이 빠르지만 배선까지 연결하면 순위가 바뀝니다. 얼마나 우회해야 하는지는 layout을 보고 별도로 정한 조건입니다. 설계 규칙을 지키면서 Y에 닿을 방법이 없다면 그 layout은 delay를 비교하기 전에 제외합니다.

원래와 같은 moment를 얻으려면 driver 몫이 8.92 ps 이하여야 합니다. 이 값을 29 fF로 나누면 저항은 약 307.6 Ω 이하여야 합니다. 다른 방법도 있습니다. Driver를 320 Ω으로 두고 배선 길이를 115 µm로 바꿔 보세요. 결과는 12.755 ps입니다. 배선을 5 µm만 줄여도 처음보다 짧아집니다.

초기 설정으로 돌려놓고 아래 그래프를 보세요. 이번에는 **배선 길이가 같을 때** driver 저항과 배선 저항 중 어느 쪽을 20% 줄이는 게 유리한지 비교합니다. 100 µm일 때와 600 µm일 때를 비교해 보세요. 배선이 길어지면 배선 자체의 저항과 capacitance가 모두 늘어나므로 배선 저항을 줄이는 편이 더 유리해집니다.

<details markdown="1">
<summary>두 결과가 역전되는 길이를 찾고 배선을 잘게 나눠 first moment 검산하기</summary>

```python
from math import isclose

def moments(L, rd=400, r=2, c=0.2, load=5, n=100):
    # Ω × fF = 0.001 ps. Place each slice's capacitance at its midpoint.
    driver = rd * (load + c*L)
    wire = r*L*load + 0.5*r*c*L**2
    dx = L/n
    total = (rd + r*L)*load
    total += sum((rd + r*(i+0.5)*dx)*c*dx for i in range(n))
    assert isclose(driver + wire, total)
    return driver/1000, wire/1000

assert sum(moments(100)) == 13
assert sum(moments(200)) == 28
for L in range(1, 601):
    driver, wire = moments(L)
    if wire > driver:
        print(L, "µm: wire saving first exceeds driver saving")
        break
assert L == 377
```

초기 설정에서 배선 길이를 µm 단위로 하나씩 늘리면 377 µm에서 처음으로 배선 저항을 줄이는 쪽이 더 유리해집니다. 배선 길이가 늘수록 배선 저항이 기여하는 항이 더 빠르게 커지기 때문입니다.

여기서는 두 **저항**을 같은 비율로 줄였을 때를 비교합니다. 전압이 같으면 저항은 전류에 반비례합니다. Effective current가 20% 늘었다고 해서 저항이 20% 줄었다는 뜻은 아닙니다. 실제로 소자를 바꾸면 input capacitance도 달라질 수 있습니다. 공정 후보를 비교할 때는 해당 소자의 모델을 적용하고 입력과 배선 조건을 맞춰 다시 측정해야 합니다.

</details>

### 옆 배선의 전압도 동시에 변한다면?

두 배선 사이에 있는 capacitor에 흐르는 전류는 두 배선 사이의 전압 차이가 **얼마나 빨리 변하느냐**에 따라 달라집니다. A에서 이 capacitor로 흐르는 전류는 $C_c\,d(V_A-V_B)/dt$입니다. 두 전압이 같은 기울기로 변하면 이 capacitor를 통해서는 전류가 흐르지 않습니다. B의 전압이 일정하면 이 capacitor가 A의 load에 기여하는 값은 $C_c$입니다. B가 같은 속도로 반대 방향으로 변하면 A에서는 두 배의 전류를 공급해야 합니다.

{% include dtco/diagram.html unit="13" panel="3" %}

두 신호가 동시에 바뀔 때와 약간의 시차를 두고 바뀔 때는 결과가 다릅니다. 따라서 위에서 구한 배수를 모든 경우에 그대로 적용하면 안 됩니다. 한쪽 신호가 바뀌면서 일정하게 유지돼야 할 옆 배선의 전압까지 흔들기도 합니다. 이런 간섭이 **crosstalk**입니다.

전원 배선에서는 또 다른 문제가 생깁니다. 전류가 계속 흐르면 $IR$만큼 전압이 떨어져 회로에 실제로 걸리는 전압이 작아집니다. 같은 전류가 흐를 때 금속 단면적을 줄이면 전류 밀도가 커집니다. 경계면에서의 scattering 때문에 resistivity 자체가 커질 수도 있습니다. 전류가 흐르는 동안 금속 원자가 서서히 이동하는 **electromigration**에는 온도와 전류 밀도가 모두 중요합니다. [Imec의 배선 연구](https://www.imec-int.com/en/articles/mitigating-thermal-bottleneck-advanced-interconnects)는 전기적 특성과 열 문제를 함께 다룹니다.

### 쓰기 요청 신호는 어느 배선으로 보낼까?

115 µm짜리 배선을 쓰기로 결정하기 전에 배선 층을 바꿔야 하는 곳을 확인해 봅시다. 먼저 기준이 되는 100 µm 배선에서 저항이 40 Ω인 via를 하나 추가합니다. 배선 시작점에 놓을 때와 맨 끝의 receiver 직전에 놓을 때 first moment가 같을까요?

<details markdown="1">
<summary>Via를 통과한 전류가 어느 capacitor를 충전하는지 확인하기</summary>

앞에 놓으면 $40\times25/1000=1$ ps가 늘고, 끝에 놓으면 $40\times5/1000=0.2$ ps가 늘어납니다. Via의 저항은 같지만 앞에 놓은 via를 통과하는 전하량이 다섯 배입니다. Via 자체의 capacitance는 무시한 계산입니다.

</details>

**설계 문제.** 5 track에 네 열인 cell을 쓰면 면적이 줄어듭니다. 배선 길이가 115 µm이고 driver 저항이 320 Ω이라면 moment도 원래의 13 ps보다 0.245 ps 작습니다. 그런데 이 배선에 40 Ω짜리 via를 하나 더 넣어야 한다면 여전히 유리할까요?

<details markdown="1">
<summary>같은 via를 양쪽 끝에 번갈아 놓고 계산해 보세요</summary>

배선 자체의 capacitance는 23 fF, receiver는 5 fF입니다. Driver 바로 뒤에 via를 놓으면 1.12 ps가 늘어나 총 13.875 ps입니다. Receiver 바로 앞에 놓으면 0.2 ps만 늘어나 총 12.955 ps입니다. 이 계산에서는 두 번째 경우에만 13 ps보다 작습니다. 배선 층이 바뀌어도 단위 길이당 저항과 capacitance는 그대로라고 가정했고 via 자체의 capacitance는 빼고 계산했습니다. 차이가 0.045 ps밖에 안 되니 실제로 어느 쪽을 쓸지는 두 layout에서 각각 RC를 추출해 파형을 비교한 뒤 정하는 게 좋겠습니다.

</details>

**Receiver 바로 앞에 via를 둔 안부터 검증해 봅시다.** 다음 gate의 입력 전압은 언제 전원 전압의 절반에 도달할까요? 균일한 배선을 32등분해 같은 크기의 저항으로 나타내고, 구간마다 capacitance를 양 끝에 절반씩 나눠 놓습니다. 이렇게 구한 파형을 보면 순위가 바뀝니다.

| 요청 해제 시 receiver에서 비교한 값 | Moment (ps) | 50% 도달 시간 (ps) |
|:--|--:|--:|
| 기존 100 µm | 13.000 | 9.288 |
| 115 µm, driver 쪽에 via | 13.875 | 9.970 |
| 115 µm, receiver 쪽에 via | 12.955 | 9.383 |

새로 제안한 두 경로 중에서는 여전히 receiver 쪽에 via를 둔 안이 빠릅니다. 그런데 **둘 다 기존 배선보다 늦게 절반에 도달합니다.** Step과 파형 사이의 면적이 작아져도 중간 전압을 지나는 시각은 오히려 늦어질 수 있습니다.

<details markdown="1">
<summary>두 경로의 순위가 바뀌는지, 구간 수를 늘려도 결과가 같은지 확인하기</summary>

각 node에서 최종 전압까지 남은 전압을 최종 전압으로 나눈 값을 벡터 $u$로 묶습니다. 처음에는 모든 성분이 1입니다. Capacitance를 대각선에 놓은 행렬을 $C$, conductance 행렬을 $G$라고 하면 각 node에서 들어오는 전류와 나가는 전류가 같다는 조건은 $C\dot u=-Gu$입니다. 저항의 양 끝 중 전압이 미지수인 쪽은 각각 대각 성분에 conductance를 더합니다. 양쪽 다 미지수라면 두 node를 잇는 대칭 위치에도 conductance에 음수를 붙여 넣습니다. 전압 차에 $\sqrt{C}$를 곱해 변수를 바꾸면 대칭 행렬 $C^{-1/2}GC^{-1/2}$을 얻습니다. 이 행렬의 고윳값이 각 지수함수의 감쇠율입니다. 각 지수함수에 가중치 `w`를 곱해 더하면 receiver에서 최종 전압까지 남은 비율이 나옵니다. 각 항을 적분하면 moment를, 시간 구간을 반씩 나눠 찾으면 절반에 도달하는 시각을 구할 수 있습니다.

```python
import numpy as np

def line_response(length, rd, n, via=0):
    r = np.r_[rd/1000, np.full(n, 0.002*length/n)]  # kΩ
    c = np.full(n+1, 0.2*length/n)  # fF
    c[[0, -1]] /= 2
    if via:
        r = np.append(r, via / 1000)
        c = np.append(c, 5)
    else:
        c[-1] += 5
    g = 1 / r
    G = np.diag(g) + np.diag(np.r_[g[1:], 0])
    G -= np.diag(g[1:], 1) + np.diag(g[1:], -1)
    rate, q = np.linalg.eigh(G / np.sqrt(np.outer(c, c)))
    w = q[-1] * (q.T @ np.sqrt(c)) / np.sqrt(c[-1])
    lo, hi = 0.0, 100.0
    assert w @ np.exp(-rate*hi) < 0.5
    for _ in range(50):
        t = (lo + hi) / 2
        if w @ np.exp(-rate*t) > 0.5:
            lo = t
        else:
            hi = t
    return w @ (1/rate), t

for n in (4, 16, 32):
    for length, rd, via in [(100,400,0), (120,320,0), (115,360,0), (115,320,40)]:
        moment, t50 = line_response(length, rd, n, via)
        if length == 100:
            reference = moment, t50
        if via:
            assert moment < reference[0] and t50 > reference[1]
        print(n, length, rd, via, round(moment, 5), round(t50, 5))
```

Via가 driver 쪽에 있으면 driver 저항 320 Ω에 더하면 됩니다. Receiver 쪽에 있으면 5 fF 부하 앞에 node를 하나 더 둡니다. 구간 수를 16개에서 32개로 늘려도 절반에 도달하는 시각은 각 경우에 0.001 ps도 달라지지 않습니다. 이로써 선형 모델에서 구간을 충분히 잘게 나눴는지 확인할 수 있습니다. Transistor 전류가 정확한지는 별개입니다.

요청을 보낼 때는 **별도의 가정**이 필요합니다. 배선을 충전해 두고 전원을 ground로 바꿉니다. 선형 회로에서는 이때 남은 전압이 앞의 충전 과정에서 최종 전압까지 남은 차이와 같은 모양으로 줄어듭니다. NMOS 두 개의 합성 저항이 기존 cell에서는 500 Ω, 작은 cell에서는 400 Ω이라고 가정해 봅시다. 배선을 32등분하고 `line_response(100, 500, 32)`를 계산하면 50%에 도달하는 시간은 11.023 ps입니다. 작은 cell에서 receiver 바로 앞에 via를 둔 경우는 `line_response(115, 400, 32, 40)`로 계산하면 10.939 ps입니다. 이 가정에서는 작은 cell이 요청을 더 일찍 보내지만 해제는 더 늦게 합니다.

</details>

쓰기 요청을 **시작**하는 시각을 실제로 구하려면 직렬로 연결된 NMOS 두 개에 흐르는 전류와 입력 파형이 필요합니다. 충전할 때의 특성만으로는 언제 요청이 도착할지 알 수 없습니다. 요청을 해제할 때는 출력이 올라가는 조건, 보낼 때는 내려가는 조건이 필요합니다. Block 안의 transistor를 매번 전부 시뮬레이션하지 않고도 양쪽 delay와 다음 gate에 들어가는 파형 정보를 구할 수 있을까요?
