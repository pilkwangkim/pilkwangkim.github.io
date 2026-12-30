---
title: "DTCO 16 · Gate가 작아졌는데 칩 크기는 왜 그대로일까?"
description: "간단한 논리식이 배선까지 끝난 layout으로 바뀌는 과정을 따라갑니다. 배선 공간이 부족할 때 어떤 문제가 생기는지 계산하고 OpenROAD에서 면적과 timing, 전력 보고서를 읽습니다."
date: 2026-12-16 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, openroad, rtl]
topic: dtco
math: true
lang: ko
translation_key: dtco-16
series: dtco-from-scratch
series_order: 16
dtco_id: "16"
dtco_part: V
image:
  path: /assets/img/posts/dtco/16-cover.png
  alt: "Netlist의 NAND, inverter, D flip-flop이 실제 cell로 배치되고 배선으로 연결된 모습"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/16-mobile-cover.png
  mobile_width: 1280
  mobile_height: 972
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

같은 논리 회로라도 gate를 어디에 놓느냐에 따라 한 주기 안에 계산을 끝낼 수도 있고, 그러지 못할 수도 있습니다. Gate를 한곳에 모으면 일부 배선은 짧아지지만 다른 배선이 지나갈 공간이 부족해질 수 있습니다. 설계 팀이 gate의 전체 면적을 10% 줄였다고 합시다. Chip 한가운데를 지나는 배선 때문에 chip 크기는 그대로 둬야 할 수도 있을까요?

입력 pin 두 개와 register 하나를 잇는 간단한 회로부터 생각해 봅시다. Clock이 상승할 때마다 두 입력이 모두 high이면 high를, 아니면 low를 저장합니다. Verilog로는 이렇게 씁니다.

```verilog
module sample(input wire clk, a, b, output reg q);
  always @(posedge clk) q <= a & b;
endmodule
```

이렇게 어떤 값을 언제 저장할지 표현하는 설계 방식을 **register-transfer level**(RTL)이라고 합니다. AND를 어떤 gate로 구현할지, 각 gate를 어디에 놓을지, 데이터와 clock이 얼마나 긴 배선을 거쳐 register에 도달할지는 코드에 없습니다.

`posedge clk`는 clock이 low에서 high로 바뀌는 순간을 가리킵니다. `a & b`는 한 bit씩인 두 입력의 AND를 계산합니다. 여기서 `<=`는 대소 비교가 아니라 **nonblocking assignment**입니다. Simulator는 clock edge에서 오른쪽 식을 먼저 계산하고, 같은 시뮬레이션 시각 안에서 조금 뒤에 저장값을 갱신하도록 예약합니다. 그래야 여러 register가 갱신 전의 값을 동시에 읽을 수 있습니다. 이 기호로 실제 회로의 clock-to-Q delay까지 지정하는 건 아닙니다.

Clock이 올라갈 때 a는 high, b는 low라면 low가 저장됩니다. 그다음 a는 그대로 두고 b를 high로 바꿔 보세요. AND를 계산하면 이제 high지만 q는 다음 rising edge까지 바뀌지 않습니다. 이 예에는 reset이나 초기값이 없어서 처음으로 값을 제대로 읽기 전까지는 q에 무엇이 들어 있을지 알 수 없습니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 논리식을 실제 cell로 바꾸기

**Logic synthesis**는 같은 연산을 하는 논리 회로를 구성하고 다듬는 과정입니다. 이때 실제 library에서 쓸 수 있는 cell로 회로를 구현하는 작업을 **technology mapping**이라고 합니다. NAND는 AND의 결과를 반전하므로 그 뒤에 inverter를 붙이면 다시 AND가 됩니다. 이 출력을 flip-flop의 D에 연결하면 됩니다. Library에 적절한 AND가 있다면 그걸 써도 됩니다. 같은 cell을 여러 번 쓸 때 각각을 instance라고 합니다. **Netlist**에는 instance의 이름과 각 pin이 어떻게 연결되는지가 기록됩니다.

NAND에 U1, inverter에 U2라는 이름을 붙이겠습니다. 두 입력이 모두 high이면 신호가 안정된 뒤 U1/Y가 low입니다. 이 값이 U2/A로 전달되어 U2/Y는 high가 됩니다. 이번에는 U2의 위치만 바꿔 보세요. 논리적으로는 연결이 하나도 달라지지 않지만 U2/A로 가는 배선이 길어져서 register가 제때 결과를 못 받을 수도 있습니다. 논리 연산이 맞는지만 다시 확인해서는 timing 문제를 찾을 수 없는 이유입니다.

**Process design kit**(PDK)에는 해당 공정의 모델, 층 정보, 설계 규칙 등이 들어 있습니다. 실제로 쓸 회로는 standard-cell library가 제공합니다. 각각의 파일에서 같은 이름이 같은 대상을 가리켜야 합니다. 예를 들어 U1이라는 instance에 특정 NAND를 썼다면 netlist의 Y는 Liberty의 timing 정보와 LEF의 pin 도형에서도 같은 출력이어야 합니다. 제약 조건 파일인 SDC에 clock과 그 밖의 timing 조건을 지정하면 합성 도구는 면적이 크더라도 빠른 cell을 써야 할지 판단할 수 있습니다.

## 거리는 언제부터 중요해질까?

**Floorplan**을 정할 때는 cell을 놓을 core의 경계와 메모리 같은 대형 block의 위치, 외부 pin의 위치, cell을 줄지어 놓을 수 있는 영역을 정합니다. 각 줄에 전원도 공급해야 합니다. **Placement** 단계에서는 배선 거리와 timing, 특정 구역에 cell이 얼마나 몰리는지를 고려해 대략적인 위치를 잡습니다. 이어서 legalization을 통해 허용된 site에 cell이 서로 겹치지 않게 배치합니다. 서로 연결된 cell은 가까이 있을수록 좋겠지만 한곳에 pin이 너무 많이 모이면 배선할 공간이 모자랍니다.

**Clock tree synthesis**(CTS)는 clock을 여러 곳에 전달할 수 있도록 분기와 driver를 구성하는 작업입니다. Verilog에서 이름이 `clk` 하나여도 실제로 그 신호를 받아야 하는 register 수천 개를 한자리에 놓을 수는 없습니다. 두 register로 이어지는 clock 경로의 delay 차이가 바로 두 register 사이의 clock skew입니다. 이제 모든 곳에 clock이 동시에 도착한다고 가정하는 대신 실제로 구성한 경로의 delay를 반영해 timing을 검사할 수 있습니다.

{% include dtco/diagram.html panel="2" %}

[Global routing](https://openroad.readthedocs.io/en/latest/main/openroad/grt/README.html)은 각 구역에 배선이 얼마나 들어가는지 고려해 대략적인 경로를 정합니다. [Detailed routing](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html)에서는 실제로 쓸 track과 via를 선택하고 pin까지 연결합니다. 구역 전체로는 여유가 있어도 특정 pin에 규칙을 지키면서 연결할 방법이 없을 수 있습니다.

## Core 한가운데에 세로선을 그어 보면

Core를 위에서 아래까지 가로지르는 세로선을 하나 그어 보세요. 선의 양쪽을 연결하는 net이라면 적어도 한 번은 이 선을 지나야 합니다. 수평 배선에 한 층만 쓰고, 서로 다른 배선이 각각 track 하나씩을 차지하며, 외곽을 돌아갈 수 없다고 하겠습니다. Track 두 개는 다른 용도로 비워 둡니다. 계산하기 쉽게 pitch를 2 µm로 크게 잡습니다. 한 변의 길이가 $H$인 정사각형 core에서 한 pitch가 온전히 들어가는 칸만 세면 이 선을 지날 수 있는 track은 $\lfloor H/2\rfloor-2$개입니다. $H$는 µm 단위로 넣습니다.

여기서는 배치한 cell의 전체 면적을 정사각형 core 면적으로 나눈 비율을 **utilization**이라고 하겠습니다. 위치가 고정된 macro는 없습니다. Cell의 면적 합이 960 µm²이고 utilization이 60%라면 core 면적은 1,600 µm², 한 변은 40 µm입니다. 쓸 수 있는 track이 열여덟 개이므로 서로 다른 net 열일곱 개가 지날 자리는 있습니다.

여기서 두 번의 나눗셈은 성격이 다릅니다. Cell 면적을 목표 utilization으로 나누면 core 면적이 나옵니다. 이 값은 연속적으로 바뀝니다. 반면 한 변의 길이를 pitch로 나눈 뒤에는 소수점 아래를 버려야 합니다. Track 하나가 온전히 들어가지 않는 여유 공간은 배선 수를 셀 때 쓸 수 없죠. 한 변의 길이를 구할 때 제곱근을 취하는 이유도 생각해 보세요. 가로와 세로를 각각 같은 비율로 줄이면 면적은 그보다 더 큰 비율로 줄어듭니다.

Cell 면적을 864 µm²로 줄여 봅시다. Utilization을 유지하면 core 면적은 1,440 µm²이고 한 변은 약 37.95 µm입니다. 이제 track이 열여섯 개밖에 남지 않습니다. Cell은 모두 들어가는데 열일곱 번째 배선이 지나갈 곳이 없습니다.

먼저 net 열일곱 개를 연결할 때 cell 면적을 줄이면 어떤 일이 생기는지 확인해 보세요. 이번에는 net 수를 열여덟 개로 늘려 봅시다. 배선이 모두 지나가려면 core 한 변의 길이를 원래보다 얼마나 줄일 수 있을까요?

{% include dtco/experiment.html %}

이렇게 특정 단면에서 배선 수를 세어 보면 배선이 불가능한 경우를 가려낼 수 있습니다. 반대로 track 수가 충분하다고 해서 모든 배선을 연결할 수 있다는 보장은 없습니다. 실제 설계라면 양쪽 끝의 cell을 옮기거나 다른 층을 더 쓰거나 가로세로 비율을 바꾸거나 막혀 있던 track을 비워 볼 수 있습니다.

<details markdown="1">
<summary>Cell에서 아낀 10% 중 core에서도 줄일 수 있는 면적은?</summary>

신호용 열일곱 개와 비워 둔 두 개를 합치면 한 변의 길이가 적어도 38 µm여야 합니다. 이 단면의 배선 수와 최대 utilization 60%를 모두 만족하는 가장 작은 정사각형의 면적은 1,444 µm²입니다. Cell 면적을 10% 줄여도 이 경우 core에서 줄일 수 있는 면적은 최대 9.75%입니다. 신호가 하나 더 늘어 열여덟 개가 되면 최소 면적이 원래의 1,600 µm²로 돌아갑니다.

```python
from math import floor, sqrt

def capacity(area, utilization):
    side = sqrt(area/utilization)
    return floor(side/2) - 2

def minimum_square(area, demand, max_utilization=0.60):
    return max(area/max_utilization, (2*(demand+2))**2)

assert capacity(960, 0.60) == 18
assert capacity(864, 0.60) == 16
for demand in (17, 18):
    core = minimum_square(864, demand)
    print(demand, core, 100*(1-core/1600))
assert minimum_square(864, 18) == 1600
```

</details>

## 배선이 끝나면 어떤 파일이 남을까?

**DEF**에는 LEF에서 정의한 cell과 층을 이용해 instance의 위치와 배선 경로를 기록할 수 있습니다. 배선 도형에서 저항과 capacitance를 추출해 **SPEF**로 저장하면 어느 net에 어떤 저항과 capacitor가 있는지 알 수 있습니다. 이제 timing 분석 도구는 cell이 신호에 어떻게 반응하는지뿐 아니라 다음 gate까지 전달되는 과정에서 배선이 어떤 영향을 주는지도 계산할 수 있습니다. Cell 내부의 전체 layout과 최상위 배선 등의 도형을 합친 결과는 흔히 **GDSII**로 저장합니다.

최종 layout을 확인할 때 서로 다른 두 가지 검사가 필요합니다. **Design rule checking**(DRC)은 배선 폭과 간격 등 도형이 설계 규칙에 맞는지 확인합니다. **Layout versus schematic**(LVS)은 layout에서 추출한 소자와 연결 관계를 원래 의도한 회로와 대조합니다. 배선 간격은 잘 지켰지만 다른 pin에 연결했다면 간격 검사는 통과해도 LVS에서 문제가 됩니다. 두 검사 모두 통과해도 원하는 clock 주기로 동작한다는 뜻은 아닙니다.

{% include dtco/diagram.html panel="3" %}

같은 신호를 파일마다 어떻게 기록하는지 따라가 보세요. Netlist를 보면 U1/Y가 U2/A를 구동한다는 걸 알 수 있습니다. LEF에는 각 cell의 원점을 기준으로 pin의 위치가 나옵니다. DEF에는 cell을 어디에 놓고 어떻게 배선했는지가, SPEF에는 그 배선의 전기적 특성이 담깁니다. Gate의 timing model은 Liberty에서, 언제까지 결과가 나와야 하는지는 SDC에서 찾습니다. 이때 다른 net의 데이터를 잘못 연결해도 그럴듯한 delay가 나올 수 있습니다.

## OpenROAD에서 SKY130 HD로 구현한 Ibex 살펴보기

[OpenROAD Flow Scripts 튜토리얼](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html)에 공개 프로세서 예제가 있습니다. OpenROAD Flow Scripts를 줄여서 ORFS라고 합니다. 필요한 도구를 설치했다면 ORFS 저장소의 최상위 디렉터리에서 시작하세요. 사용한 저장소 버전과 [Ibex 설정 파일](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/master/flow/designs/sky130hd/ibex/config.mk), 도구별 버전도 함께 기록해 두세요.

실행하기 전에 짧은 파일 두 개만 읽어 봅시다. [이 버전의 설정 파일](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/designs/sky130hd/ibex/config.mk)에서 `DESIGN_NAME`은 `ibex_core`이고 `CORE_UTILIZATION`은 50입니다. 백분율로 표시한 floorplan 단계의 목표값이지, clock buffer를 넣고 timing까지 조정한 뒤 측정한 값이 아닙니다. `SDC_FILE`에 적힌 [같은 버전의 제약 조건](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/designs/sky130hd/ibex/constraint.sdc)을 보면 clock 주기는 8.0 ns, 입출력에 할당한 비율은 0.2입니다. 이만큼의 시간은 어디에 쓰일까요?

{% include dtco/diagram.html panel="4" %}

스크립트는 `clk_i`에 clock을 하나 지정하고 실제 pin에 연결하지 않은 **virtual clock**을 하나 더 만듭니다. Virtual clock은 block 바깥 회로에서 신호를 주고받는 시각의 기준입니다. Layout 안에 별도로 clock tree를 만들 필요가 없습니다. 입력에는 이 기준 시각에서 $8.0\times0.2=1.6$ ns 뒤에 신호가 block 경계에 도착한다고 설정했습니다. 출력은 바깥 회로에서 신호를 읽을 기준 시각보다 1.6 ns 먼저 준비되어야 합니다.

두 clock의 기준 시각이 같고 한 주기 안에 전달하는 경로라면 입력에서 register까지 신호가 전달되고 setup 조건까지 만족하는 데 6.4 ns를 쓸 수 있습니다. Register에서 출력으로 가는 경로라면 이 6.4 ns에 clock-to-Q도 포함됩니다. 반면 block 내부의 register에서 다른 register로 가는 경로는 입출력 경계를 지나지 않으므로 어느 쪽의 시간도 뺄 필요가 없습니다. 그림에서는 clock 도착 시각의 차이와 uncertainty, 경로별 예외 조건을 생략했습니다. 어느 항목을 반영했는지는 실제 timing report에서 확인할 수 있습니다.

<details markdown="1">
<summary>두 실행 결과를 비교하기 전에 가정 하나만 바꿔서 계산해 보기</summary>

입출력에 할당한 비율은 0.2로 유지하고 주기를 7 ns로 바꿨다고 하죠. 이제 입출력에 할당한 시간은 1.4 ns, 내부에서 쓸 수 있는 시간은 5.6 ns입니다. 만약 바깥 소자가 여전히 1.6 ns를 필요로 한다면 내부에 남는 시간은 5.4 ns입니다. 주파수만 바꿨다고 생각했는데 이웃한 block의 성능에 대한 가정까지 달라진 셈입니다. 두 결과를 비교하기 전에 외부 회로에 필요한 시간이 고정값인지 주기에 비례하는 값인지부터 확인해야 합니다.

</details>

```bash
git rev-parse HEAD
cd flow
make DESIGN_CONFIG=./designs/sky130hd/ibex/config.mk
make gui_final DESIGN_CONFIG=./designs/sky130hd/ibex/config.mk
```

GUI의 Tcl 콘솔에서 다음 명령으로 면적, timing, 전력 보고서를 확인합니다.

```tcl
report_design_area
report_worst_slack
report_tns
report_power
```

<details markdown="1">
<summary>두 번의 실행 결과가 다르면 어디부터 확인할까?</summary>

`results/sky130hd/ibex/base/`에서 합성 직후의 netlist `1_2_yosys.v`와 최종 netlist `6_final.v`를 비교해 보세요. [앞서 살펴본 버전의 Makefile](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/Makefile#L399)을 보면 ORFS는 `1_2_yosys.v`를 읽어 합성 단계의 데이터베이스 `1_synth.odb`를 만듭니다. 최적화 도중에 driver가 추가되거나 gate 크기가 바뀌었나요? `3_place.odb`, `4_cts.odb`, `5_route.odb`에는 각 단계의 배치와 배선 정보가 저장됩니다. 최종 timing을 볼 때는 의도한 조건과 `6_final.spef`의 parasitic 정보가 실제로 반영됐는지 확인하세요. 파일이 생성된 것과 그 안의 값이 분석에 쓰인 것은 별개입니다.

`reports/sky130hd/ibex/base/`에 `congestion.rpt`와 `5_route_drc.rpt`가 생성됐다면 내용을 확인합니다. 검사가 정상적으로 끝나서 기록할 위반 사항이 없는 경우와 해당 단계를 아예 실행하지 않은 경우를 구분해야 합니다. [Flow 설정 변수](https://openroad-flow-scripts.readthedocs.io/en/latest/user/FlowVariables.html)를 보면 floorplan 크기와 목표 utilization 중 어떤 값을 고정했는지 확인할 수 있습니다.

전력은 leakage, cell 내부에서 소비한 전력, net의 switching에 쓴 전력으로 나눠 봅니다. **VCD**에는 시간에 따른 신호 변화가 기록됩니다. **SAIF**에는 신호가 몇 번 바뀌었는지, high인 시간이 얼마였는지 등을 요약할 수 있습니다. 어떤 workload를 어느 구간에서 시뮬레이션했는지, 결과에 기록된 신호 이름이 회로와 얼마나 잘 대응하는지 확인해야 합니다. 기본 activity 값을 썼다면 전력도 그 가정에 따른 추정치입니다. 실제 workload에서 측정한 결과로 볼 수는 없습니다.

</details>

## 공정을 바꾼 뒤 합성부터 다시 해도 공정한 비교일까?

<details markdown="1">
<summary>무엇을 비교하려는지에 따라 달라집니다</summary>

새 공정에서도 쓸 수 있는 netlist와 배치, 배선을 고정하면 전기적 모델이 달라진 영향만 따로 보기 좋습니다. 기존 layout이 새 공정에서도 규칙을 만족해야 합니다. 반면 같은 설계 조건에서 합성부터 배치와 배선까지 다시 하면 새 library를 활용해 도구가 어떤 회로를 만들어 낼 수 있는지 알 수 있습니다. 가능하다면 두 결과를 함께 제시하세요. Netlist가 바뀌면 앞에서 core 크기를 제한했던 그 단면을 지나는 배선 수도 달라질 수 있습니다.

</details>

Clock tree를 만든 뒤 timing report를 확인했더니 같은 register에서 setup과 hold를 모두 위반했다고 합시다. Clock tree는 그대로 둔 채 데이터가 지나는 회로만 바꿔 두 문제를 모두 해결할 수 있을까요?
