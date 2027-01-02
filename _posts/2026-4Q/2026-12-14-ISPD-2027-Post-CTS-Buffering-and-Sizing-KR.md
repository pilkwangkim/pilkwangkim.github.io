---
title: "ISPD 2027: 칩 설계를 위한 신호 타이밍 최적화"
description: "회로에서 신호가 너무 빨리 도착해도 문제가 됩니다. ISPD 2027의 공개 AES 설계에서 가장 빠른 조건의 hold 위반은 195곳에서 7곳으로 줄었고, 이 항목의 감점은 0점이 됐습니다. 회로를 어떻게 바꾸고, 남은 위반을 왜 감점하지 않는지 직접 계산해 봅니다."
date: 2026-12-12 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, ispd-2027, buffering, eda, gate-sizing, openroad, optimization, static-timing-analysis]
math: true
interactive_labs: [ispd, ispdcell, ispdcost]
image:
  path: /assets/img/posts/ispd-2027/cover.webp
  alt: "주황색 clock tree가 register 세 개에 연결되고 청록색 data net은 한쪽 가지에만 buffer가 있습니다."
  width: 2160
  height: 1215
  fit: contain
  hide_caption: true
pin: false
published: true
topic: dtco
lang: ko
translation_key: ispd-2027-post-cts-buffering-and-sizing
---

<style>
article .content :is(h2,h3)[id]{scroll-margin-top:4.5rem}
article .content :is(#two-bits,#contest-task,#hold-limits,#design-costs,#vt-step,#rank-edits,#compare-methods){scroll-margin-top:9rem}
.ispd-plot{max-width:576px;margin:1.8rem auto 2rem;scroll-margin-top:4.5rem}
@media(min-width:769px){
.gslide-image img[src*="/assets/img/posts/ispd-2027/"][src$=".svg"]{width:min(88vw,900px);height:auto;max-height:94vh;object-fit:contain}
}
article .content .ispd-plot .img-link{display:block;width:100%;margin:0}
.ispd-plot img{display:block;width:100%;height:auto;border-radius:10px}
.ispd-plot figcaption{font-size:.94rem;line-height:1.65;margin:.75rem .25rem 0}
article .content details.ispd-proof{margin:1.2rem 0 1.65rem;padding:.75rem 1rem;border-left:3px solid #268c88;background:rgba(69,132,148,.055);border-radius:0 .45rem .45rem 0}
article .content .ispd-proof summary{cursor:pointer;font-weight:600;line-height:1.55}
article .content .ispd-proof[open] summary{margin-bottom:1rem}
article .content .ispd-proof>:last-child{margin-bottom:.3rem}
article .content .ispd-proof summary,article .content .ispd-plot figcaption{word-break:keep-all;overflow-wrap:anywhere}
article .content table.ispd-slacks:not(.rouge-table) :is(th,td):first-child{white-space:nowrap;width:4.75rem}
@media(max-width:520px){
article .content details.ispd-proof{padding:.6rem .7rem}
article .content mjx-container[display="true"]{font-size:min(104%,4.6vw)!important}
}
@media(max-width:575.98px){
article.technical-article .content .table-wrapper table:is(.ispd-samples,.ispd-hold,.ispd-contributions){width:100%;min-width:0;font-size:.84rem;font-variant-numeric:tabular-nums}
article.technical-article .content .table-wrapper table:is(.ispd-samples,.ispd-hold,.ispd-contributions) :is(th,td){padding:.52rem .27rem;white-space:nowrap}
}
@media(max-width:415px){
article.technical-article .content .table-wrapper table.ispd-contributions{font-size:clamp(.73rem,3.6vw,.84rem)}
article.technical-article .content .table-wrapper table.ispd-contributions :is(th,td){padding:.45rem .11rem}
}
@media(max-width:380px){
article.technical-article .content .table-wrapper table.ispd-samples :is(th,td){font-size:.8rem;white-space:normal;word-break:keep-all}
}
</style>

물체가 보이면 1, 보이지 않으면 0을 보내는 센서가 있습니다. 물체 하나가 지나가는 동안 네 번 측정했더니 `0, 1, 1, 0`이 나왔습니다. 1이 나올 때마다 세면 물체가 두 개였다고 잘못 판단합니다. **직전 값이 0이고 지금 값이 1일 때만** 세면 물체가 처음 나타난 순간에 딱 한 번 셉니다.

센서의 현재 값만 화면에 표시한다면 신호가 빨리 전달될수록 새 값을 일찍 볼 수 있습니다. 그런데 물체 수를 세려면 첫 번째 저장 소자가 새 값을 받는 동안 두 번째 소자가 첫 번째 소자에 남아 있던 직전 값을 복사해야 합니다. 복사가 끝나기 전에 새 값이 두 번째 소자까지 도착하면 양쪽에 새 값이 저장될 수 있습니다. 그러면 물체가 방금 나타났는지, 이전부터 있었는지 구별할 수 없습니다. [ISPD 2027 대회][contest]에서 때로는 신호를 일부러 늦춰야 하는 이유입니다.

직전 값이 0인지 확인하는 방법은 간단합니다. 0을 1로, 1을 0으로 뒤집는 **inverter**를 쓰면 직전에 물체가 없었을 때만 1이 나옵니다. 직전 값을 그대로 저장해 뒀다가 뒤집어도 되고, 뒤집어서 저장해도 됩니다. 아래 그림에서는 신호가 전달되는 시간을 비교하려고 세 회로 모두 저장 소자 사이에 inverter를 넣었습니다. 뒤에 나올 센서 회로에서는 두 측정값을 나란히 볼 수 있게 원래 값대로 저장하고, 직전 값이 0인지 검사할 때 뒤집습니다.

각 소자가 언제 입력을 읽을지는 **clock**이 정합니다. 참가자는 clock을 전달하는 회로는 그대로 두고 데이터가 지나가는 경로를 바꿉니다. 신호가 너무 일찍 도착하면 입력값을 그대로 내보내는 **buffer**를 중간에 넣어 늦춰 볼 수 있습니다. 반대로 너무 늦게 도착하면 더 큰 전류로 부하를 충전할 수 있는 inverter로 바꿔 봅니다. 어떤 변경이 유리한지 판단하려면 바꾼 뒤의 도착 시각과 전력, 최적화에 걸린 시간까지 따져 봐야 합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/contest-overview.svg" alt="같은 두 저장 소자 사이에서 원래 회로, buffer를 추가한 회로, 더 큰 inverter로 교체한 회로를 비교합니다." width="540" height="494">
<figcaption>끝에 작은 원이 붙은 삼각형이 inverter입니다. 세 회로 모두 왼쪽 출력 Q가 1에서 0으로 바뀌면 오른쪽 입력 D는 0에서 1로 바뀝니다. 점선은 원래 회로에서 D가 바뀌는 시각입니다. 이 예에서는 buffer를 넣으면 그보다 늦게, inverter를 X1에서 X2로 바꾸면 그보다 일찍 신호가 도착합니다.</figcaption>
</figure>

**바로 가기** / [대회 과제](#contest-task) / [두 경로의 timing 실습](#lab-ispd-timing-window) / [AES 채점](#public-data) / [변경 후보 비교](#rank-edits) / [제출 방법](#delivery)

## 0. 이번 값과 직전 값을 어떻게 구별할까?

**Flip-flop 하나는 언제 값을 저장할까?**

**Flip-flop**은 0 또는 1을 기억하는 회로입니다. **D**는 값을 넣는 입력이고, **Q**는 저장한 값이 나타나는 출력입니다. 언제 D를 읽을지는 **CK**에 들어오는 신호가 정합니다. 이 신호가 0과 1을 주기적으로 오가는 **clock**입니다.

그림 1A의 flip-flop은 CK가 0에서 1로 바뀌는 순간, 즉 **상승 edge**마다 D를 읽습니다. 처음에 Q는 0입니다. D를 미리 1로 바꿔 두면 상승 edge에서 1을 읽고 잠시 뒤 Q도 1이 됩니다. CK가 올라간 뒤 그 결과가 Q에 나타나기까지 걸리는 시간이 **clock-to-Q**입니다. 그 뒤에는 D가 0으로 돌아가도 다음 상승 edge까지 Q는 1을 유지합니다.

**왜 edge 전후에도 D를 그대로 둬야 할까요?** 칩에서는 낮은 전압과 높은 전압으로 0과 1을 나타냅니다. D의 전압이 바뀌면 그 변화가 내부 저장 회로에 전달되기까지 시간이 걸립니다. Clock에 맞춰 입력을 차단하는 데도 시간이 걸립니다. 이번 값이 너무 늦게 들어오면 저장 회로에 미처 도달하지 못하고, 다음 값이 너무 일찍 들어오면 아직 저장 중인 값에 영향을 줄 수 있습니다.

- **Setup time**은 읽을 값이 edge **전부터** 안정돼 있어야 하는 최소 시간입니다.
- **Hold time**은 같은 값이 edge **뒤에도** 유지돼야 하는 최소 시간입니다.

[D를 일정하게 유지해야 하는 구간][capture]을 **timing window**라고 합니다. 예를 들어 setup이 40 ps이고 hold가 35 ps라면, 상승 edge를 0 ps로 놓았을 때 D는 **−40 ps부터 +35 ps까지** 같은 값이어야 합니다. 1 ps(picosecond)는 1조 분의 1초입니다.

<figure class="ispd-plot" id="capture-window">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/capture-window.svg" alt="CK가 올라가는 순간을 0 ps로 놓으면 입력 D는 −40 ps부터 +35 ps까지 1이어야 한다. 출력 Q는 edge 뒤에 1이 되고 D가 나중에 0으로 내려가도 1을 유지한다." width="540" height="488">
<figcaption>그림 1A. 왼쪽에서 오른쪽으로 시간이 흐릅니다. 각 파형의 높은 쪽이 1, 낮은 쪽이 0입니다. 파란 구간과 초록 구간 내내 D가 1입니다. 흰 원에서 읽은 1이 잠시 뒤 Q에 나타납니다. 오른쪽 끝에서 D가 0으로 내려가도 Q는 1입니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Hold가 35 ps라면 Q도 35 ps 동안 바뀌면 안 될까?</summary>

**Q는 그 전에 바뀌어도 됩니다.** Hold는 입력 D에 대한 조건입니다. 가령 clock-to-Q가 25 ps라면 edge에서 읽은 1이 25 ps 뒤에 Q에 나타납니다. 그때도 D는 10 ps 더 1을 유지해야 합니다. 그림 1A에서 Q가 초록 구간 안에서 올라가는 이유입니다.

입력 조건을 어기면 [어느 값이 언제 출력될지 보장할 수 없습니다][ff-timing]. 원래 값이 저장될 수도, 다른 값이 저장될 수도 있습니다. 내부 전압이 한동안 0과 1 사이에 머물러 출력이 늦게 결정되는 현상을 **metastability**라고 합니다. 위반할 때마다 이 현상이 일어나는 것은 아닙니다.

</details>

**직전 측정값은 왜 따로 기억해야 할까요?**
{: #two-bits }

둘 다 새 값 1을 저장하면 물체가 방금 나타났는지, 아까부터 있었는지 알 길이 없습니다. 그래서 flip-flop 두 개에 **서로 다른 시점의 값**을 남깁니다. 왼쪽 D에는 센서를 연결하고 오른쪽 D에는 왼쪽 Q를 연결합니다. 처음 그림에서는 두 소자 사이에 inverter를 넣었지만, 센서 회로에서는 직전 값을 그대로 저장한 뒤 오른쪽 Q에서 나온 값을 뒤집습니다. 왼쪽이 새 값을 읽을 때 오른쪽은 왼쪽에 있던 이전 값을 읽어야 합니다.

두 출력을 모두 0으로 초기화하고 첫 측정값 0을 읽으면 두 출력은 `00`으로 남습니다. 오른쪽의 0은 한 번 더 측정한 값이 아니라 초기값입니다. 그다음 두 번의 측정값은 모두 1입니다. 매번 왼쪽 D에서 setup과 hold 조건을 만족한다고 가정합니다. 표에는 출력이 안정된 뒤의 값을 **왼쪽 Q(이번 값), 오른쪽 Q(직전 값)** 순서로 적었습니다.

| 시점 | 두 출력 | 회로가 알아낸 것 |
|---|:---:|---|
| 첫 측정 직후 | `00` | 물체 없음 |
| 처음 감지한 뒤 | `10` | 방금 들어왔음 |
| 한 번 더 감지한 뒤 | `11` | 계속 있었음 |
{: .ispd-samples }

**`10`은 “지금은 보이고 직전에는 안 보였다”는 뜻입니다.** 반면 `11`은 “두 번 연속 보였다”는 뜻입니다. `00 → 10 → 11`에서 가운데 `10`을 건너뛰면 물체가 새로 들어왔다는 표시가 사라집니다. 이 회로에서 `00 → 11`로 곧장 바뀌면 물체 하나를 통째로 놓칩니다.

<details class="ispd-proof" markdown="1">
<summary>센서가 한 번만 1을 보내면? - Verilog로 두 경우 비교하기</summary>

입력이 `1, 0, 0` 순서라면 두 출력은 `00 → 10 → 01 → 00`으로 바뀝니다. `01`은 지금은 물체가 없고 직전에는 있었다는 뜻입니다. 두 번 연속 1을 보낸 경우와 마찬가지로 `10`은 한 번만 나타납니다.

Verilog는 회로의 동작과 연결을 기술하는 언어입니다. 아래 코드를 `sample.v`로 저장하세요. `posedge ck`는 상승 edge를 뜻합니다. `<=`로 값을 대입하는 두 줄은 모두 이전 상태에서 입력을 읽고 나중에 출력을 갱신합니다. 그래서 오른쪽은 갱신 전의 왼쪽 Q를 받습니다. `rose`는 두 출력이 `10`일 때만 1이 되는 감지 신호입니다.

여기서는 두 flip-flop에 같은 clock을 동시에 보내 **저장되는 값의 순서**만 확인합니다. `#5 ck = ~ck`를 반복하면 5 ns마다 clock이 반전됩니다. 주기는 10 ns입니다. 배선 지연은 아래의 물리 회로 예에서 따로 계산합니다.

```verilog
`timescale 1ns/1ps
module sample;
  reg ck = 0, sensor = 0;
  reg left_q = 0, right_q = 0;
  wire rose = left_q & ~right_q;

  always @(posedge ck) begin
    left_q  <= sensor;
    right_q <= left_q;
    $strobe("sensor=%b  Q=%b%b  rose=%b",
            sensor, left_q, right_q, rose);
  end

  initial begin
    #2 sensor = 1;
    repeat (4) #5 ck = ~ck;
    sensor = 0;
    repeat (4) #5 ck = ~ck;
  end
endmodule
```

Icarus Verilog가 설치된 환경에서는 `iverilog -g2012 -o sample.vvp sample.v && vvp sample.vvp`로 실행합니다. 위 코드는 물체가 **두 번 연속** 감지되는 경우입니다.

```text
sensor=1  Q=10  rose=1
sensor=1  Q=11  rose=0
sensor=0  Q=01  rose=0
sensor=0  Q=00  rose=0
```

첫 `repeat (4)`를 `repeat (2)`로 바꾸면 센서 값이 1인 동안 상승 edge가 한 번만 생깁니다. 이제 `10` 다음에는 `01`이 나옵니다.

</details>

**같은 clock을 쓰는데 왜 오른쪽에서 40 ps 늦게 읽을까?**

두 flip-flop은 같은 clock을 쓰지만 clock이 각 CK까지 가는 길은 다릅니다. 그림 1B에서 아래쪽 파란 선을 따라가면 한 곳에서 출발한 신호가 양쪽 CK로 갈라집니다. 왼쪽 Q가 바뀌든 그대로 있든 오른쪽 CK에는 clock이 도착합니다. **왼쪽 Q에서 오른쪽 D로 가는 초록색 선은 데이터가 지나는 별도의 경로**입니다.

회로도에서 두 파란 선의 길이가 비슷해 보이는 이유는 **회로도가 무엇이 어디에 연결됐는지만 보여 주기 때문**입니다. 실제 칩에서는 배선 길이가 다를 수 있고, 길이가 같아도 저항이나 연결된 입력 수가 다르면 전압이 바뀌는 데 걸리는 시간이 달라집니다. 파란 삼각형은 신호를 받아 같은 값을 다음 배선으로 내보내는 **buffer**입니다. 이 부품을 거치는 시간도 더해야 합니다.

<figure class="ispd-plot" id="clock-routes">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/clock-routes.svg" alt="Clock이 공통 구간을 50 ps 동안 지난다. 갈림점부터 왼쪽 CK까지는 buffer 하나를 거쳐 50 ps, 오른쪽 CK까지는 두 개를 거쳐 90 ps가 더 걸린다." width="540" height="509">
<figcaption>그림 1B. 아래 막대의 길이가 각 경로에 걸리는 시간을 나타냅니다. 갈라지기 전까지 50 ps, 갈라진 뒤에는 왼쪽으로 50 ps, 오른쪽으로 90 ps가 걸린다고 가정합니다.</figcaption>
</figure>

왼쪽 CK까지는 50 + 50 = **100 ps**, 오른쪽 CK까지는 50 + 90 = **140 ps**가 걸립니다. 같은 edge가 두 CK에 도착하는 시각의 차이가 [**clock skew**][clock-skew]입니다. 앞의 50 ps는 두 경로가 공유하므로 갈라진 뒤의 시간만 비교하면 됩니다. 오른쪽이 **90 − 50 = 40 ps** 늦습니다. 이 차이는 그림에서 가정한 두 갈래의 지연에서 나옵니다. 삼각형이 하나 더 있다고 해서 항상 40 ps가 더 걸리는 것은 아닙니다.

<details class="ispd-proof" markdown="1">
<summary>배선 길이가 비슷해도 왜 차이가 날까? - SPICE로 부하만 바꿔 보기</summary>

전압을 올리려면 배선과 여기에 연결된 입력 pin에 전하를 공급해야 합니다. 전압을 같은 만큼 올리는 데 더 많은 전하가 필요할수록 **capacitance** C가 큽니다. 전류가 얼마나 흐르기 어려운지는 **저항** R로 나타냅니다. [실제 clock 경로][cts-wire]에서는 긴 배선 중간에 buffer를 넣어 지연을 줄이기도 합니다.

여기서는 buffer를 빼고 두 갈래의 저항을 모두 1 kΩ으로 맞춥니다. Capacitance만 144 fF와 202 fF로 달리합니다. `src`에 같은 전압을 걸고 `a`와 `b`가 각각 0.5 V에 도달할 때까지 기다립니다. 이렇게 시간에 따라 전압을 계산하는 회로 시뮬레이터가 **SPICE**입니다.

```text
* Same wire resistance, different total capacitance
Vclk src 0 PULSE(0 1 100p 1p 1p 600p 1200p)
R1 src a 1k
R2 src b 1k
C1 a 0 144f
C2 b 0 202f
.tran 0.1p 650p
.meas tran ta TRIG v(src) VAL=0.5 RISE=1 TARG v(a) VAL=0.5 RISE=1
.meas tran tb TRIG v(src) VAL=0.5 RISE=1 TARG v(b) VAL=0.5 RISE=1
.meas tran skew_ps PARAM='(tb-ta)*1e12'
.end
```

`two-loads.cir`로 저장하고 `ngspice -b two-loads.cir`를 실행합니다. `R1`과 `R2`는 resistor, `C1`과 `C2`는 capacitor, `0`은 전압의 기준점입니다. `.meas`는 입력이 0.5 V를 지나는 순간부터 각 출력이 0.5 V를 지날 때까지 걸린 시간을 잽니다.

ngspice 41에서 `ta`는 9.981344 × 10⁻¹¹초(99.81 ps), `tb`는 1.400159 × 10⁻¹⁰초(140.02 ps)였습니다. 두 시각의 차이 `skew_ps`는 약 **40.2 ps**입니다. 전압이 계단처럼 변할 때 단순한 RC 회로가 최종 전압의 절반에 이르는 시간은 약 0.693 × R × C입니다. 두 갈래의 차이는 0.693 × 1,000 Ω × (202 − 144) fF ≈ 40.2 ps입니다. 이 실험에서는 capacitance 차이만으로도 그림 1B와 비슷한 시차가 생깁니다.

</details>

**오른쪽 CK가 40 ps 늦는 동안, 새 값이 먼저 도착하지 않을까?**

이 예에서는 clock이 먼저 도착합니다. **오른쪽은 첫 번째 edge에서 여전히 0을 읽어야 합니다.** 왼쪽 CK가 처음 올라간 순간을 0 ps로 놓고 비교해 봅시다. 그림 1B의 100 ps와 140 ps에서 각각 100 ps를 빼면 왼쪽은 0 ps, 오른쪽은 40 ps입니다. 둘 다 **같은 첫 번째 edge**입니다.

새 값은 왼쪽 Q에 나타나는 데 25 ps, 거기서 오른쪽 D까지 가는 데 60 ps가 걸린다고 가정합니다. 합하면 **85 ps**입니다. 연속한 두 상승 edge 사이의 시간인 **clock 주기**는 800 ps로 두겠습니다. 그러면 두 번째 edge는 왼쪽에 800 ps, 오른쪽에 840 ps에 도착합니다.

<figure class="ispd-plot" id="two-samples">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/two-samples.svg" alt="첫 번째 edge에서 왼쪽 Q는 25 ps에 1이 되지만 오른쪽 D는 85 ps에야 1이 된다. 오른쪽은 40 ps에 0을, 두 번째 edge인 840 ps에 1을 읽어 865 ps에 Q가 1이 된다." width="540" height="505">
<figcaption>그림 1C. 왼쪽 열은 첫 번째 상승 edge, 오른쪽 열은 두 번째 상승 edge 전후입니다. 각 열에 두 flip-flop의 신호가 모두 나옵니다. 가운데 긴 시간은 생략했습니다. 초록색 구간에는 오른쪽 D가 그대로 유지돼야 합니다. 흰 원에서 읽은 값은 차례로 0과 1입니다.</figcaption>
</figure>

- **0 ps**에 왼쪽이 1을 읽습니다. **25 ps**에 왼쪽 Q가 1이 됩니다.
- **40 ps**에 오른쪽이 읽는 값은 0입니다. 왼쪽 Q는 이미 1이지만, 그 변화가 아직 오른쪽 D에 도달하지 않았습니다. 오른쪽 Q는 0을 유지하고 두 출력은 **`10`**으로 남습니다.
- **85 ps**에 오른쪽 D가 1이 됩니다. 첫 edge의 hold 기한인 40 + 35 = 75 ps가 이미 지났습니다. D가 바뀌어도 **오른쪽 Q는 여전히 0**입니다.
- **800 ps**에 왼쪽이 다시 1을 읽어 왼쪽 Q는 그대로입니다. **840 ps**에 오른쪽이 두 번째로 D를 읽습니다. 이제 1입니다. **865 ps**에 오른쪽 Q까지 1이 되어 **`11`**이 됩니다.

**Clock보다 나중에 도착하기만 하면 될까?**

아닙니다. 오른쪽이 40 ps에 0을 읽으려면 D가 그 전 40 ps와 그 뒤 35 ps 동안, 즉 **0 ps부터 75 ps까지** 0이어야 합니다. [그림 1A](#capture-window)의 흰 원을 40 ps로 옮겨 놓은 셈입니다. 여기서 setup time 40 ps는 flip-flop이 요구하는 시간이고, skew 40 ps는 두 clock 경로의 지연 차이입니다. 두 값이 같은 것은 우연입니다.

<figure class="ispd-plot" id="first-edge">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/intro-edge.svg" alt="오른쪽 CK가 40 ps에 올라간다. 오른쪽 D가 85 ps에 바뀌면 10 ps의 여유가 있지만 65 ps에 바뀌면 75 ps까지 유지해야 하는 0을 10 ps 일찍 잃는다." width="540" height="435">
<figcaption>그림 1D. 파란 선은 오른쪽 CK입니다. 아래 두 줄은 오른쪽 D가 서로 다른 시각에 바뀌는 두 경우를 보여 줍니다. 그림 1C에서는 75 ps가 지난 뒤인 85 ps에 D가 바뀌고, 오른쪽 Q는 865 ps가 돼서야 1로 바뀝니다. 반면 D가 65 ps에 바뀌면 hold를 위반하므로 이 파형만으로는 어떤 값이 저장될지 알 수 없습니다.</figcaption>
</figure>

왼쪽 Q에서 오른쪽 D까지 걸리는 시간만 60 ps에서 40 ps로 줄여 봅시다. 새 값은 25 + 40 = **65 ps**에 도착합니다. Clock보다 25 ps 늦게 왔지만 D가 0을 유지해야 하는 35 ps에는 10 ps가 모자랍니다. 이것이 **hold 위반**입니다.

**그러면 실제로 `00 → 11`이 됐을까요?** 파형만으로는 알 수 없습니다. 65 ps에 바뀐 것은 입력 D입니다. 첫 번째 edge 뒤에 오른쪽 Q가 0을 유지했을 수도 있습니다. 다만 hold 조건을 어겼기 때문에 두 출력이 `10`으로 안정된다고 보장할 수 없습니다.

데이터 경로에 buffer를 넣어 1의 도착을 20 ps 늦추면 다시 85 ps가 되어 hold를 통과합니다. 그렇다고 한없이 늦출 수는 없습니다. 오른쪽이 다음 edge인 840 ps에 1을 읽으려면 그보다 40 ps 앞선 **800 ps까지** 1이 도착해야 합니다. 그보다 늦으면 **setup 위반**입니다.

**두 조건을 모두 지키면 무엇을 얻을까요?** [두 출력](#two-bits)에 이번 값과 직전 값이 나란히 남습니다. 이제 물체가 처음 나타난 순간에만 1이 되는 감지 신호 `rose`를 만들 수 있습니다. 두 비트를 비교하는 데는 논리 소자(**gate**) 두 개면 충분합니다.

- **NOT**은 0과 1을 뒤집습니다. 오른쪽 Q에 NOT을 연결하면 직전에 물체가 없었을 때만 1이 나옵니다.
- **AND**는 두 입력이 모두 1일 때만 1을 냅니다. 여기에 왼쪽 Q와 방금 뒤집은 값을 넣습니다.

<figure class="ispd-plot" id="arrival-detector">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/arrival-detector.svg" alt="왼쪽 Q를 AND에 바로 연결하고 오른쪽 Q는 NOT을 거쳐 연결한다. 왼쪽과 오른쪽이 각각 1과 0일 때만 rose가 1이다." width="540" height="466">
<figcaption>그림 1E. 오른쪽 Q가 0이면 삼각형 끝에 작은 원이 붙은 NOT gate에서 1이 나옵니다. 초록색 행에서만 AND의 두 입력이 모두 1입니다. 표의 각 행은 두 출력이 안정된 뒤에 읽은 값입니다.</figcaption>
</figure>

처음 예에서 센서가 `0, 1, 1, 0`을 보낼 때 두 출력은 `00 → 10 → 11 → 01`, `rose`는 **0 → 1 → 0 → 0**이 됩니다. 센서가 두 번 연속 1을 보내도 물체는 한 번만 셉니다. 이전 값을 기억하는 일은 flip-flop이 맡습니다. 반면 NOT과 AND는 두 Q의 현재 값만으로 `rose`를 결정합니다. 이렇게 현재 입력만으로 출력이 정해지는 회로를 **combinational logic**이라고 합니다. 입력이 바뀌면 신호가 gate를 통과하는 시간만큼 지나서 결과가 나옵니다.

[ISPD 2027 대회][contest]의 참가자는 이런 회로의 동작을 그대로 유지하면서 **어느 경로를 얼마나 앞당기거나 늦출지** 결정하는 프로그램을 만듭니다. 주최 측은 비공개 설계 여덟 개에 이 프로그램을 실행해 timing과 전력, 배치와 배선 변화, 실행 시간을 함께 채점합니다. Hold를 위반하면 직전 값을 제대로 저장한다는 보장이 없습니다. 그러니 위반이 한 곳이라도 있으면 감점을 받을 것 같습니다. 실제로는 위반한 곳이 많을수록 감점이 클까요, 아니면 모자란 시간이 길수록 클까요?

> **주최 측이 최적화한 AES 암호화 회로는 가장 빠른 조건(BC)에서 일곱 곳이 hold를 위반합니다. 그런데 왜 hold 감점은 0점일까요?**
>
> **가장 큰 위반 폭과 일곱 곳의 위반 폭 합계가 모두 [채점 허용치][config] 이내이기 때문입니다.** [주최 측 측정값][aesr]을 보면 최댓값은 **0.7747 ps**로 10 ps보다 작고, 합계는 **2.786 ps**로 1,000 ps보다 작습니다. [12월 잠정 채점식][scorer]은 각 허용치를 넘은 만큼만 점수를 깎습니다. [6절](#hold-limits)에 두 허용치를 적용하는 방법이, [7절](#public-data)에 원본의 195곳과 비교한 계산이 나옵니다.
{: .prompt-tip }

**회로와 타이밍** / [1절 OpenROAD](#openroad) / [2절 clock 모형](#2-ideal-clock에서-실제-clock-tree로) / [3절 실습](#timing) / [4절 회로 변경](#moves)과 [PPA](#ppa) / [5절 동작 조건](#scenes)

**채점과 실험** / [6절 채점식](#score) / [7절 AES 계산](#public-data) / [8절 Python 예제](#examples)와 [실행 환경](#run) / [9절 보고서 읽기](#optimizer)

**최적화와 제출** / [10절 후보 선택](#rank-edits) / [11절 비교 실험](#compare-methods) / [12절 제출](#delivery)

**실습 바로 가기** / [지연 조절](#lab-ispd-timing-window) / [Buffer 위치](#lab-ispd-buffer) / [Corner 비교](#lab-ispd-corners) / [Hold 감점](#lab-ispd-hold-budget) / [NAND 교체](#lab-ispd-vt-trial) / [후보 순위](#lab-ispd-edit-rank) / [실행 시간](#lab-ispd-runtime)

## 1. 어떤 설계를 받아 무엇을 돌려줄까?

[그림 1D](#first-edge)에서는 두 flip-flop 사이에 buffer를 넣어 신호를 20 ps 늦췄습니다. 참가자가 만드는 프로그램은 이런 변경이 필요한 경로를 찾고, 쓸 부품과 위치를 정합니다. 입력은 **부품의 위치와 clock을 전달할 경로가 이미 정해진 설계**입니다. 프로그램은 데이터 경로를 수정한 뒤 **어떤 부품을 어떻게 연결했는지**와 **각 부품을 어디에 놓았는지**를 두 파일에 담아 돌려줍니다.
{: #contest-task }

[International Symposium on Physical Design(ISPD)][symposium]은 논리 회로를 실제 칩으로 구현하는 방법을 다루는 학술대회입니다. UC San Diego ABKGroup의 Yiting Liu가 이끄는 2027년 설계 대회의 주제는 **MCMM Post-CTS Buffering and Sizing**입니다.

센서 회로가 대회 입력과 같은 형태를 갖추기까지 어떤 과정을 거치는지 살펴봅시다. 하나 이상의 flip-flop에 값을 저장하는 단위를 **register**라고 합니다. 예제에는 1비트 register가 두 개 있습니다. **RTL(register-transfer level)**로 동작을 기술할 때는 “매번 왼쪽에 새 측정값을 저장하고, 오른쪽에는 방금 전까지 왼쪽에 있던 값을 저장한다”고 정합니다. 이 설명만으로는 1이 오른쪽 D에 65 ps 만에 닿을지, 85 ps가 걸릴지 알 수 없습니다.

그 시간을 계산하려면 실제로 어떤 부품을 쓰고 어디에 놓았는지, clock이 어떤 경로로 전달되는지 알아야 합니다. 참가자가 받는 설계는 이미 세 단계를 거쳤습니다.

1. **Logic synthesis**에서는 필요한 gate와 flip-flop을 라이브러리에 미리 설계해 둔 회로 부품(**standard cell**)으로 구현합니다. Pin 구성과 크기, 동작 특성을 정해 둔 부품의 종류를 **master**, 그 부품을 회로에 가져다 쓴 개별 사본을 **instance**라고 합니다.
2. **Placement**에서는 각 instance의 위치를 정합니다. Cell을 놓는 줄을 row, 줄 안에서 위치를 정하는 기본 단위를 site라고 합니다. **Legalization**에서는 cell을 site에 맞추고 겹침을 없앱니다.
3. **Clock tree synthesis(CTS)**에서는 clock 신호를 각 register로 전달할 cell과 배선으로 **clock tree**를 만듭니다. 대회는 이 작업을 마친 시점(**Post-CTS**)에서 시작합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/placement.svg" alt="위쪽은 U1, U2, U3의 연결 관계, 아래쪽은 같은 세 cell을 한 줄에 배치하고 양쪽 register에 clock을 연결한 모습이다." width="540" height="414">
<figcaption>그림 2. 위쪽 회로도에서 U2가 신호를 보내는 곳은 U3입니다. 아래쪽 배치도에서는 U2와 U3가 얼마나 떨어져 있는지도 알 수 있습니다. 파란 선은 clock 배선입니다.</figcaption>
</figure>

그림 2에서는 센서의 두 register 사이만 떼어 냈습니다. 값을 보내는 쪽이 U1, 받는 쪽이 U3입니다. 둘 사이에 넣은 **buffer** U2는 그림 1E의 NOT과 달리 삼각형 끝에 작은 원이 없습니다. 입력과 같은 비트를 출력하므로 신호가 전달되는 시간을 바꾸면서도 전달할 값은 그대로 유지할 수 있습니다.

그림 2의 U1, U2, U3는 각각 instance의 이름입니다. `U1/Q`는 U1의 출력 단자(pin) Q를 뜻합니다. 여기서 출발한 신호는 **n1 → 삼각형으로 그린 buffer U2 → n2**를 거쳐 `U3/D`에 도착합니다.

- 같은 신호를 주고받도록 연결된 pin들의 집합이 **net**입니다. 신호를 내보내는 출력 pin이 **driver**, 신호를 받는 입력 pin 하나하나가 **load**입니다. 한 출력에 연결된 load의 개수를 **fanout**이라고 합니다.
- Cell 안에서 입력의 변화가 출력으로 어떻게 전달되는지 나타내는 관계가 **timing arc**입니다. 신호가 배선과 cell을 따라 목적지까지 가는 길이 **path**입니다.

그림 3에서는 보내는 register를 L(Launch), buffer를 U, 받는 register를 G로 부르겠습니다. 여기에 수신부 F를 하나 더 연결합니다. `L/Q`에서 출발한 n1에 직접 연결된 입력은 `F/D`와 `U/A`이므로 **fanout은 2**입니다. `G/D`는 U의 출력 `U/Y`에서 시작하는 별도 net인 n2에 연결됩니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/net-path.svg" alt="Q에서 나온 n1은 F의 D와 buffer U의 입력으로 갈라진다. U의 출력은 별도 net인 n2를 거쳐 G의 D로 간다." width="540" height="324">
<figcaption>그림 3. 초록색 net은 F와 U의 입력 pin까지 이어집니다. F로 가는 경로는 여기서 끝납니다. G로 가는 경로는 U를 통과해 주황색 net을 한 번 더 거칩니다.</figcaption>
</figure>

예를 들어 G에만 데이터가 너무 일찍 도착한다면 U를 더 느린 buffer로 바꿔 볼 수 있습니다. 이때 **F에서도 다시 시간을 재야 합니다.** F로 가는 길에 U가 없는데 왜 그럴까요? L은 n1의 두 입력을 함께 구동합니다. 새 U의 입력에 전하를 더 많이 채워야 한다면 n1의 전압이 더 천천히 바뀌어 F에도 신호가 늦게 도착할 수 있습니다. [4절](#branch-load)에서 다른 예로 배선과 입력이 만드는 부하를 숫자로 계산해 봅니다.

### OpenROAD는 어디에 쓰일까?
{: #openroad }

[**OpenROAD**][road]는 칩에 부품을 배치하고 배선을 연결한 뒤 신호가 제때 도착하는지 분석하는 오픈소스 프로그램입니다. 그림 3에서 U를 바꿀 때도 이 도구로 교체 전후의 F와 G를 함께 검사할 수 있습니다.

1. **연결을 확인합니다.** 설계를 메모리에 보관하는 [OpenDB][odb]에서 U의 위치와 종류를 읽고, U와 함께 n1에 연결된 F의 입력을 찾습니다.
2. **배선의 전기적 특성을 추정합니다.** 먼저 **global routing**으로 대략적인 배선 경로를 정합니다. 배선의 위치와 길이를 바탕으로 신호 지연에 영향을 주는 저항(R)과 capacitance(C)를 추정합니다.
3. **F와 G에서 각각 setup과 hold를 검사합니다.** [OpenSTA][sta]는 cell의 지연 정보와 배선 RC를 이용해 신호가 가장 이르거나 늦게 도착할 시각을 계산하고, clock 주기 등 설계 조건에 비춰 여유 시간을 구합니다. 입력 비트를 하나씩 바꿔 가며 시뮬레이션하지 않고 경로를 따라 시간을 계산하는 방법을 **static timing analysis(STA)**라고 합니다.

<figure class="ispd-plot" id="toolchain">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/toolchain.svg" alt="참가자 프로그램이 OpenROAD로 변경 효과를 확인하고 채택 여부를 결정한다. 대회 평가기는 저장된 DEF와 Verilog를 읽는다." width="540" height="470">
<figcaption>그림 4. 가로 화살표는 최적화 도중 참가자 프로그램이 OpenROAD에 물어보고 답을 받는 과정입니다. 아래 화살표를 따라가면 평가기에 무엇을 넘기는지 알 수 있습니다.</figcaption>
</figure>

**U를 교체할지 결정하는 코드는 참가자가 직접 작성합니다.** 주최 측은 OpenROAD의 자동 최적화 기능인 [Resizer][rsz]로 비교용 설계를 만듭니다. [대회 규정][clarify]에 따라 참가자는 이 최적화 기능을 직접 호출하거나 다른 명령을 통해 간접적으로 실행할 수 없습니다.

프로그램은 최종 설계를 두 파일로 내보냅니다. **Verilog netlist**(`.v`)에는 부품과 연결을, **DEF**(Design Exchange Format, `.def`)에는 연결과 배치 정보를 기록합니다. U를 새로 넣었다면 두 파일에 U의 이름과 양쪽 연결이 일치해야 합니다. 평가기는 두 파일을 다시 읽어 논리 기능과 배치가 적법한지 검사하고, 배선을 새로 추정해 timing과 전력을 측정합니다.

<details class="ispd-proof" markdown="1">
<summary>두 파일의 연결은 어떻게 대조할까?</summary>

그림 3의 U를 방금 추가했다고 합시다. 추가 전에는 `L/Q`가 `F/D`와 `G/D`를 직접 구동했습니다. 이제 두 파일에서 각각 출력 pin을 하나 고르고 거기서 직접 닿는 입력 pin을 적습니다.

- `L/Q`에서 출발하면 `F/D`와 `U/A`가 나와야 합니다.
- `U/Y`에서 출발하면 `G/D` 하나만 나와야 합니다.

만약 Verilog에서만 `G/D`를 옮겼다면 DEF에서는 여전히 `L/Q`에 연결돼 있습니다. 두 표현에서 G가 결국 같은 비트를 받더라도 U를 거치는 경로는 한쪽에만 있습니다. 어느 쪽의 배선 지연을 계산해야 할지부터 달라집니다. 두 파일의 연결이 일치하면 그다음에는 DEF에서 U가 다른 cell과 겹치지 않는지도 확인합니다.

</details>

<details class="ispd-proof" markdown="1">
<summary>Verilog 네 줄로 그림 3의 연결 따라가기</summary>

그림 3의 연결만 발췌한 예시입니다. 부품 이름은 flip-flop을 `DFF`, buffer를 `BUF`로 줄여 썼습니다. 각 부품의 동작은 별도의 라이브러리에서 정의합니다. `.D(n1)`은 “이 부품의 D를 n1에 연결한다”라고 읽습니다.

```verilog
DFF L (.CK(clk), .D(din), .Q(n1));
DFF F (.CK(clk), .D(n1),  .Q(qf));
BUF U (.A(n1),   .Y(n2));
DFF G (.CK(clk), .D(n2),  .Q(qg));
```

`n1`이 세 번 나옵니다. 첫 줄의 `L/Q`가 driver이고 `F/D`와 `U/A`가 load입니다. U의 출력 `U/Y`에서 시작하는 새 net `n2`는 `G/D`로 이어집니다. F와 G에 전달되는 비트는 같아도 U를 거치는 쪽은 G뿐입니다. 이 네 줄만으로는 각 배선의 길이까지 알 수 없습니다.

</details>

<details class="ispd-proof" markdown="1">
<summary>대회 이름을 풀어 보면 무엇을 고를 수 있을까?</summary>

| 용어 | 참가자가 결정할 일 |
|---|---|
| Post-CTS | 주어진 clock tree를 유지하고 data path에서 허용된 부분만 수정합니다. |
| Buffering | 어떤 수신단을 직접 연결하고 어느 가지에 buffer를 넣을지 정합니다. |
| Sizing | 논리 기능은 그대로 두고 drive strength나 threshold voltage가 다른 cell로 교체합니다. 역할이 같은 입력 pin끼리는 연결을 맞바꿀 수도 있습니다. |
| MCMM, multi-corner multi-mode | 여러 전기적 조건(corner)과 동작 방식(mode)에서 모두 동작하는 설계 한 벌을 만듭니다. |

</details>

<details class="ispd-proof" markdown="1">
<summary>첫 프로그램을 만들 때 어떤 지식이 필요할까?</summary>

| 필요한 지식 | 직접 해 볼 일 |
|---|---|
| Boolean logic과 순차 회로 | D에 어떤 값이 와야 하는지, Q가 어느 pin인지, 신호를 홀수 번 반전하면 왜 결과가 달라지는지 설명합니다. |
| CMOS 회로에서의 저항과 capacitance | Drive strength를 키웠을 때 앞단 gate가 오히려 느려질 수 있는 이유를 찾습니다. |
| Timing graph와 제약 조건 | 두 slack을 손으로 계산하고 각각 어느 clock edge를 기준으로 삼았는지 표시합니다. |
| Placement와 routing | Buffer 하나를 놓을 수 있는 자리를 찾고 부하가 달라지는 net을 짚어 봅니다. |
| 수치 최적화 | 후보별 효과를 점수로 환산한 뒤 재배선 결과가 예상에서 빗나간 이유를 확인합니다. |
| Linux, Tcl, Python 또는 C++ | 새 프로세스에서 같은 계산을 재현합니다. 단위를 확인하고 두 출력 파일이 같은 회로를 나타내는지 검사합니다. |

</details>

U를 교체하면 데이터가 도착하는 시각은 바뀝니다. 이 데이터가 제때 도착했는지 알려면 비교할 기준이 하나 더 필요합니다. 바로 F와 G가 각각 clock을 받는 시각입니다. 대회에서는 이 clock tree를 그대로 둡니다.

## 2. Ideal clock에서 실제 clock tree로

그림 1D의 빨간 파형에서 **데이터가 도착하는 65 ps는 그대로** 둡니다. Clock이 양쪽에 동시에 도착하는 **ideal clock** 모형을 쓰면 오른쪽 D는 35 ps까지만 0을 유지하면 됩니다. 65 − 35 = **30 ps가 남습니다.** [그림 1B의 두 경로](#clock-routes)를 따라 계산하면 오른쪽 CK가 40 ps 늦게 올라가므로 D는 75 ps까지 0이어야 합니다. 65 − 75 = **−10 ps**입니다. 같은 설계가 첫 번째 계산에서는 통과하고 두 번째 계산에서는 실패합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/ideal-clock.svg" alt="위에서는 두 register에 clock이 동시에 도착하고 아래에서는 수신 쪽에 40 ps 늦게 도착한다." width="540" height="490">
<figcaption>그림 5. 위쪽은 2026년의 ideal clock 모형입니다. 아래쪽처럼 실제 clock tree를 따라 계산하면 이 예에서는 수신 쪽에 clock이 40&nbsp;ps 늦게 도착합니다. 그만큼 setup 여유가 늘고 hold 여유는 줄어듭니다.</figcaption>
</figure>

계산 결과가 늦게 나올 때는 값을 읽는 간격을 늘리면 그만큼 계산할 시간을 벌 수 있습니다. 그런데 이번에는 받는 쪽에서 이전 값을 미처 읽기도 전에 새 값이 도착해서 hold 조건을 위반했습니다.

**Clock을 천천히 돌리면 이 hold 위반도 사라질까요?** 첫 edge의 도착 시각과 데이터 지연이 그대로라면 사라지지 않습니다. 주기를 800 ps에서 1,000 ps로 늘려도 오른쪽이 처음 0을 읽는 시각은 40 ps입니다. 0을 지켜야 하는 기한도 40 + 35 = **75 ps**로 같습니다.

늦춰지는 것은 **다음에 1을 읽는 시각**입니다. 오른쪽의 다음 edge가 840 ps에서 1,040 ps로 밀리므로, 1이 준비돼야 하는 마감은 800 ps에서 1,000 ps로 늦춰집니다. 늦게 도착하는 신호에는 그만큼 여유가 생깁니다.

<figure class="ispd-plot" id="longer-period">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/longer-period.svg" alt="오른쪽 CK의 첫 상승은 두 경우 모두 40 ps이고 두 번째 상승만 840 ps에서 1,040 ps로 옮겨 간다." width="540" height="422">
<figcaption>그림 5A. 왼쪽 CK가 처음 올라간 때를 0으로 두고 오른쪽 CK만 그렸습니다. 초록색은 첫 edge 뒤의 hold 구간, 파란색은 다음 edge 앞의 setup 구간입니다. 주기를 200&nbsp;ps 늘려도 65&nbsp;ps에 도착한 신호는 여전히 10&nbsp;ps 이릅니다.</figcaption>
</figure>

[2026년 대회][y26]에서는 배치를 마친 설계에 ideal clock을 가정했습니다. 한 가지 동작 조건에서 setup만 검사했으므로 방금 계산한 hold는 채점 대상에 없었습니다. [2027년][rules]에는 실제 clock tree를 따라 지연을 계산하고, **같은 회로를 여러 조건에서** 검사합니다. 전압이나 온도에 따라 신호가 전달되는 속도가 달라지므로 느린 조건에서 setup을 맞추려고 고른 빠른 gate가 다른 조건에서는 hold 위반을 일으킬 수 있습니다.

여기서 **corner**는 공정, 전압, 온도 같은 전기적 조건의 조합을, **mode**는 회로를 쓰는 방식을 말합니다. 예를 들어 칩을 검사할 때는 평소에 여러 gate를 사이에 둔 두 register를 바로 이웃으로 연결해 비트를 한 칸씩 옮기기도 합니다. 여러 corner와 mode에서 같은 설계를 검사하는 일을 **MCMM(multi-corner multi-mode) 분석**이라고 합니다.

<details class="ispd-proof" markdown="1">
<summary>이전 대회에서 달라진 점과 함께 읽을 논문 세 편</summary>

[2012년][y12]과 [2013년][y13] ISPD gate sizing 대회의 목표는 timing과 전기적 제약을 만족하면서 leakage를 줄이는 것이었습니다. 신호가 늦게 도착하는 곳에서는 drive strength가 큰 cell을, 시간 여유가 충분한 곳에서는 더 작고 leakage current가 적은 cell을 고를 수 있었습니다. [2013년 문제][wire13]에서는 배선 전체를 capacitance 하나로 나타내던 방식에서 나아가 배선의 저항과 capacitance를 함께 고려했습니다. 같은 net에 연결된 두 pin도 위치에 따라 배선 지연이 달라질 수 있게 된 겁니다.

[2025년 대회][y25]는 대규모 회로의 성능을 고려한 global routing을 다뤘습니다. 2026년 대회에서도 buffer와 cell을 바꾼 뒤 배치가 적법한지 검사하고 global routing으로 배선의 저항과 capacitance를 추정했습니다.

- [Van Ginneken, 1990][vg]. 배선을 RC tree로 나타내고 수신단에서 driver 쪽으로 거슬러 올라가며 부하와 신호 도착 마감 시각을 함께 계산합니다. 어떤 buffer 배치가 최적인지는 배선 구조와 후보 위치, 지연 모델에 따라 달라집니다.
- [Trident2.0, ICCAD 2013][trident]. 빠른 내부 모델로 추정한 delay와 slew를 최종 판정에 쓰는 timing engine의 값과 비교합니다. 이번 대회라면 내부 모델이 후보의 개선, 악화 **방향**을 얼마나 자주 거꾸로 예측하는지도 따져볼 만합니다.
- [Mangiras와 Dimitrakopoulos, 2021][lr]. Incremental sizing을 시작할 때 기존 설계의 gate 선택을 반영해 Lagrange multiplier를 초기화합니다. 실험에 쓴 가상의 corner에서는 신호가 너무 일찍 도착해 생기는 위반이 없었습니다. 이번 문제에서는 hold까지 만족하는지 별도로 확인해야 합니다.

</details>

## 3. 데이터가 너무 일찍 또는 너무 늦게 도착하면 어떻게 될까?
{: #timing }

주기를 다시 **800 ps**로 놓고 [그림 1C](#two-samples)를 봅시다. 오른쪽은 40 ps에 0을, 840 ps에 1을 읽어야 합니다. [그림 1A](#capture-window)에서 배운 대로 각 edge의 40 ps 전부터(setup) 35 ps 후까지(hold) D가 일정해야 합니다. 두 번 읽으니 **D를 유지해야 하는 구간도 두 개**입니다.

- **0~75 ps**에는 첫 번째로 읽을 0을 유지합니다.
- **800~875 ps**에는 두 번째로 읽을 1을 유지합니다.

따라서 오른쪽 D를 0에서 1로 바꿔도 되는 시간은 두 구간 사이인 **75~800 ps**입니다.

[그림 1D](#first-edge)의 **65 ps와 85 ps**는 한 경로에 buffer를 넣기 전과 후를 비교한 값입니다. 그림 6은 회로가 다릅니다. 아직 buffer를 넣지 않은 상태에서 **서로 다른 두 경로**가 같은 D로 이어집니다. 데이터를 보내는 두 register에 같은 clock edge가 동시에 도착한다고 가정합니다. 두 신호는 AND gate의 서로 다른 입력으로 들어가고, 출력부터는 같은 배선을 지납니다.

AND 입력 하나를 1로 고정하면 나머지 입력이 바뀔 때 출력도 바뀝니다. 두 입력을 번갈아 1로 고정해 보면 한 번에 한 경로씩 생각할 수 있습니다. 보내는 쪽 CK에 clock edge가 도착한 순간을 0 ps로 잡으면 짧은 경로로는 **65 ps**, 긴 경로로는 **770 ps**에 D가 바뀐다고 합시다. 둘 다 CK에서 Q까지 걸리는 시간을 포함합니다. 한 주기에 D가 꼭 두 번 바뀐다는 뜻은 아닙니다.

**두 시각을 왜 따로 계산할까요?** 가장 늦은 770 ps만 보면 75 ps를 훌쩍 넘겨 도착하니 hold에도 문제가 없어 보입니다. 그러나 짧은 경로로는 65 ps에 새 값이 들어와 0을 지켜야 할 시간이 10 ps 모자랍니다. 그래서 **가장 이른 도착은 구간의 왼쪽 경계(75 ps)와, 가장 늦은 도착은 오른쪽 경계(800 ps)와** 비교합니다.

[그림 1B](#clock-routes)처럼 clock이 출발한 순간부터 시간을 세는 보고서에서는 숫자가 달라 보입니다. 왼쪽 CK까지 걸린 100 ps를 모든 시각에 더하기 때문입니다. 바꿔도 되는 구간은 **175~900 ps**, 실제로 비교할 두 도착 시각은 **165 ps와 870 ps**입니다. 기준점만 옮겼으니 10 ps가 모자란다는 결론은 그대로입니다.

데이터를 보내는 두 **launch register**에 clock이 도착하는 시각은 L = 100 ps, 데이터를 받는 **capture register**에는 C = 140 ps입니다. 이 차이가 **clock skew**입니다. 여기서는 s = C − L = +40 ps로, 양수이면 받는 쪽에 clock이 늦게 도착합니다. **Propagated clock** 모형에서는 clock tree의 cell과 배선을 따라 각 register까지 걸리는 시간을 계산합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/clock.svg" alt="두 launch register의 CK에는 100 ps, capture register의 CK에는 140 ps에 clock이 도착합니다. 두 경로가 AND에서 합쳐지고 그 뒤에 buffer를 넣을 수 있습니다." width="540" height="472">
<figcaption>그림 6. 두 경로가 공유하는 구간에 buffer를 넣으면 어느 입력이 바뀌든 도착 시각에 영향을 줍니다. 데이터 경로가 같다면 받는 쪽 clock이 40 ps 늦을 때 setup 여유는 40 ps 늘고 hold 여유는 40 ps 줄어듭니다.</figcaption>
</figure>

각 경계까지 남은 시간을 **slack**이라고 합니다. 도착 시각이 허용 구간 안에 있으면 slack은 0 이상이고, 경계를 벗어나면 부족한 시간만큼 음수가 됩니다.

데이터가 도착하는 시각은 **보내는 쪽 CK의 도착 시각 + clock-to-Q + Q에서 D까지의 지연**입니다. 뒤의 두 항을 합친 값이 앞서 가정한 65 ps와 770 ps입니다.

비교할 기준은 **받는 쪽 CK**에서 정합니다. 이번 edge는 140 ps에 도착하므로 그때부터 35 ps 동안은 0을 유지해야 합니다. 다음 edge는 140 + 800 = 940 ps에 도착하므로 그보다 40 ps 앞서 1이 준비돼야 합니다. 이 예에서 setup에 필요한 시간과 skew가 둘 다 40 ps인 것은 우연입니다.

| 검사 | 그림 6의 시간 계산 |
|---|---|
| Setup | 도착 시각 100 + 770 = 870 ps<br>마감 시각 800 + 140 − 40 = 900 ps<br>Slack = 900 − 870 = **+30 ps** |
| Hold | 도착 시각 100 + 65 = 165 ps<br>유지 기한 140 + 35 = 175 ps<br>Slack = 165 − 175 = **−10 ps** |
{: .ispd-slacks }

<figure class="ispd-plot" id="ispd-slack-window">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/slack-window.svg" alt="같은 D에서 가장 늦은 도착은 870 ps로 setup 조건을 만족하지만, 가장 이른 도착은 165 ps로 hold 기한인 175 ps보다 10 ps 이르다." width="540" height="484">
<figcaption>그림 7. 긴 경로에서는 870 ps에 데이터가 도착하므로 setup 마감인 900 ps까지 30 ps가 남습니다. 같은 D에 짧은 경로로는 165 ps에 도착합니다. 175 ps까지 이전 값을 유지해야 하므로 hold에 10 ps가 부족합니다. 초록색은 각 조건을 만족하는 구간입니다.</figcaption>
</figure>

같은 R/D에서 **긴 경로는 setup에 30 ps의 여유가 있고, 짧은 경로는 hold에 10 ps가 부족합니다.** 표의 Hold 행에 적힌 도착 시각과 유지 기한에서 각각 100 ps를 빼면 그림 1D와 같은 결과가 나옵니다. 75 ps까지 0을 유지해야 하는데 65 ps에 1이 도착했습니다. 아래 실습에서는 보내는 쪽 CK에 clock이 도착한 순간을 다시 0 ps로 둡니다.

<details class="ispd-proof" markdown="1">
<summary>Setup과 hold에서 빼는 순서가 반대인 이유</summary>

Setup에서는 마감 시각보다 일찍 도착할수록, hold에서는 원래 값을 유지해야 하는 시각보다 늦게 도착할수록 여유가 큽니다. 그래서 빼는 순서가 반대입니다.

예를 들어 도착이 5 ps 늦어졌다고 합시다. 900 ps까지 들어와야 할 신호가 870 ps 대신 875 ps에 도착하면 setup 여유는 30 ps에서 25 ps로 줄어듭니다. 반대로 175 ps까지 기다려야 할 신호가 165 ps 대신 170 ps에 도착하면 hold에 부족한 시간은 10 ps에서 5 ps로 줄어듭니다.

D에 새 값이 도착하는 시각(**arrival time**)을 A, 각 검사에서 기준이 되는 시각(**required time**)을 R이라고 하겠습니다. 출발 시각 L에 최소 지연 *d*<sub>min</sub> 또는 최대 지연 *d*<sub>max</sub>를 더하면 A가 됩니다. Setup과 hold에 필요한 시간 *U*<sub>s</sub>와 *U*<sub>h</sub>에는 각각 cell 라이브러리의 요구 시간과 설계 제약에 명시된 clock uncertainty가 포함됩니다. 두 검사에서 L과 C는 같다고 가정합니다.

$$
\begin{aligned}
A_{\max}&=L+d_{\max},\\
A_{\min}&=L+d_{\min},\\
R_s&=T+C-U_s,\\
R_h&=C+U_h.
\end{aligned}
$$

아래 두 식에 s = C − L을 대입하면 받는 쪽에 clock이 늦게 도착할수록 setup 여유는 늘고 hold 여유는 줄어드는 이유가 보입니다.

$$
\begin{aligned}
S_s &= R_s-A_{\max}=T+s-U_s-d_{\max},\\
S_h &= A_{\min}-R_h=d_{\min}-s-U_h.
\end{aligned}
$$

</details>

여기서 b는 buffer 자체의 지연이 아니라 **회로를 바꾼 뒤 D의 도착 시각이 얼마나 달라졌는지**를 나타냅니다. 두 경로가 합쳐진 뒤 D 바로 앞에 buffer를 넣으면 가장 이른 도착과 가장 늦은 도착이 모두 b ps씩 늦어진다고 가정합시다. 1 ps를 더할 때마다 hold 여유는 1 ps 늘고 setup 여유는 1 ps 줄어듭니다. 시간을 전부 ps로 쓰면 두 검사를 통과할 조건은 다음과 같습니다.

$$
\begin{aligned}
S_{\rm setup}&=30-b\ge 0,\\
S_{\rm hold}&=b-10\ge 0.
\end{aligned}
$$

Hold를 맞추려면 적어도 10 ps를 더해야 합니다. Setup까지 맞추려면 30 ps를 넘겨서는 안 됩니다. 따라서 **10 ≤ b ≤ 30**이면 됩니다. 아래에서 **여유가 같을 때**를 눌러 보세요. 20 ps를 더하면 양쪽에 10 ps씩 남습니다.

{% include interactive/article-lab.html id="ispd-timing-window" %}

**한 값만 가능**을 누르면 주기 780 ps에서 b = 10 ps만 통과합니다. 여기서 b를 1 ps씩 움직여 어느 쪽이 먼저 조건을 벗어나는지 보세요.

**해가 없을 때**를 누르면 주기가 770 ps, 추가 지연이 10 ps로 바뀝니다. Hold는 정확히 0 ps로 통과하지만 setup은 −10 ps입니다. 지연을 줄여 setup을 고치면 바로 hold가 깨집니다.

앞의 두 식을 더하면 그 이유가 보입니다. 같은 지연 b를 더할 때 hold에서 번 시간만큼 setup에서 잃습니다. 처음에 두 slack의 합은 −10 + 30 = **20 ps**였습니다. 주기를 30 ps 단축하면 다음 edge만 30 ps 앞당겨지므로 합이 **−10 ps**가 됩니다. 이 합을 주기 T로 쓰면 **T − 780 ps**입니다.

<details class="ispd-proof" markdown="1">
<summary>왜 780 ps가 경계일까? - 두 slack을 더해서 확인하기</summary>

주기 T와 skew s를 바꿀 수 있도록 앞의 계산을 다시 써 봅시다. Setup slack을 S<sub>s</sub>, hold slack을 S<sub>h</sub>라고 하겠습니다. 단위는 모두 ps입니다.

$$
\begin{aligned}
S_s&=T+s-40-(770+b),\\
S_h&=65+b-s-35,\\
S_s+S_h&=T-780.
\end{aligned}
$$

지연 b를 늘리면 setup 여유가 줄어든 만큼 hold 여유가 늘어납니다. Skew s를 늘리면 반대로 움직입니다. 두 식을 더하면 b와 s가 사라집니다. 두 slack이 모두 0 이상이려면 합도 0 이상이어야 하므로 주기는 적어도 (770 − 65) + 40 + 35 = **780 ps**여야 합니다.

주기가 780 ps이면 두 slack의 합은 0입니다. 예를 들어 s = 40 ps, b = 20 ps라면 setup은 −10 ps, hold는 +10 ps입니다. 합은 0이지만 setup을 위반합니다. **두 조건을 모두 만족하려면** 두 값이 각각 0이어야 합니다. Hold 식에 0을 대입하면 **b = s − 30**입니다. 실습에서는 지연을 더할 수만 있으므로 skew가 30 ps 이상일 때만 이 주기를 달성할 수 있습니다. 예를 들어 skew가 0이면 지연을 전혀 더하지 않아도 setup을 만족하려면 770 + 40 = **810 ps**가 필요합니다.

</details>

Skew를 40 ps로 두고 주기만 바꿔 보세요. **800 ps**에서는 20 ps의 여유를 양쪽에 나눠 쓸 수 있습니다. **780 ps**에서는 b = 10 ps일 때만 둘 다 정확히 0이 됩니다. **770 ps**에서는 합이 −10 ps라 두 조건을 동시에 만족시킬 수 없습니다. 실습에서는 원리를 확인하려고 주기와 skew를 조절했지만, 대회에서는 주어진 clock과 제약을 유지한 채 데이터 경로를 바꿔야 합니다.

<details class="ispd-proof" markdown="1">
<summary>Python 실습 - 지연을 얼마나 더하면 두 검사를 모두 통과할까?</summary>

각 줄에 추가한 지연 b, setup slack, hold slack을 ps 단위로 출력하고 마지막에 두 검사를 모두 통과했는지 표시합니다. 주기를 800에서 770으로 바꿔서도 실행해 보세요.

```python
def slack(period, skew, b):
    setup = period + skew - 40 - (770 + b)
    hold = 65 + b - (skew + 35)
    return setup, hold

for b in (0, 8, 10, 20, 30):
    setup, hold = slack(800, 40, b)
    print(b, setup, hold, min(setup, hold) >= 0)
```

```text
0 30 -10 False
8 22 -2 False
10 20 0 True
20 10 10 True
30 0 20 True
```

8 ps를 더하면 hold가 여전히 2 ps 부족합니다. 20 ps를 더하면 양쪽 모두 10 ps씩 남습니다. [4절](#ppa)에서는 이 차이로 두 buffer 중 하나를 고릅니다.

</details>

지금까지는 D 바로 앞에 buffer를 넣어 두 경로의 신호를 똑같이 늦췄습니다. 실제 설계에서는 hold에 문제가 있는 짧은 경로와 setup을 간신히 맞추는 긴 경로가 중간에 갈라지기도 합니다. 그러면 갈림점 뒤에서 짧은 쪽에만 buffer를 넣어 볼 수 있습니다. 어느 갈래를 고를지는 각 경로의 도착 시각을 계산해 보면 알 수 있습니다.

<details class="ispd-proof" markdown="1">
<summary>Skew 하나로 설명하기 어려운 경우</summary>

보수적으로 setup을 검사할 때는 launch clock과 데이터가 늦게 도착하고 capture clock은 일찍 도착하는 경우를 봅니다. Hold에서는 그 반대입니다. 실제로 짝을 지을 두 edge는 clock 정의와 timing 예외에 따라 정합니다. 대회의 [AES 설정][mcmm]은 propagated clock을 사용하며 칩 내부의 특성 편차(on-chip variation, OCV)를 반영하는 추가 지연 보정은 적용하지 않습니다. Uncertainty도 주어진 값을 그대로 씁니다.

Generated clock이나 multicycle 예외가 있으면 기준 edge가 달라질 수 있습니다. 입력 port에서 시작하는 경로는 데이터 도착 시각을 정하는 방식도 다릅니다. Hold에서 false path로 지정한 경로가 setup에서는 여전히 검사 대상일 수 있습니다. Timing engine이 공통 경로 보정값을 보고하면 한 번만 반영합니다. 상세 보고서에서 required time과 arrival time으로 slack을 다시 계산했을 때 값이 다르다면, cell을 바꾸기 전에 그 차이부터 설명할 수 있어야 합니다.

</details>

### 경로 하나에서 timing graph로

Pin을 점으로, 신호가 전달되는 방향을 화살표로 그리면 **timing graph**가 됩니다. [STA][sta]는 화살표를 따라 지연을 더해 각 pin의 도착 시각을 구합니다. 그림 8에서 A는 20 ps에, B는 35 ps에 바뀝니다. **출력 Y를 더 늦게 바꿀 수 있는 쪽은 먼저 도착한 A입니다.** A에서 Y까지는 40 ps가 더 걸려 20 + 40 = 60 ps가 됩니다. B 쪽은 10 ps만 더 걸려 35 + 10 = 45 ps입니다. 각 입력의 변화가 Y에 전달될 수 있는 경우를 따로 계산한 두 값입니다. Y가 한 번에 두 차례 바뀐다는 뜻은 아닙니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/timing-graph.svg" alt="Q에서 Y까지 A를 거치면 20과 40 ps, B를 거치면 35와 10 ps의 지연이 더해진다." width="540" height="462">
<figcaption>그림 8. 신호는 A에 먼저 도착하지만 A에서 Y까지의 지연이 더 큽니다. 각 구간의 지연을 고정한 이 예에서 Y까지 걸리는 시간은 A를 거치면 60&nbsp;ps, B를 거치면 45&nbsp;ps입니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>STA는 회로 전체에서 이 계산을 어떻게 반복할까?</summary>

Pin을 꼭짓점으로 놓고 timing arc와 net 연결을 화살표로 그리면 timing graph가 됩니다. Pin u에서 v로 향하는 화살표의 지연을 u의 도착 시각에 더합니다. 가장 늦은 도착 시각은 구간별 최대 지연을 더한 값 중 최댓값이고, 가장 이른 도착 시각은 최소 지연을 더한 값 중 최솟값입니다. 이때 같은 조건에서 비교할 수 있는 경로끼리만 묶습니다.

$$
\begin{aligned}
A_{\max}(v)&=\max_{u\to v}\{A_{\max}(u)+d^{\max}_{uv}\},\\
A_{\min}(v)&=\min_{u\to v}\{A_{\min}(u)+d^{\min}_{uv}\}.
\end{aligned}
$$

Arrival time은 신호가 흐르는 방향으로, required time은 반대 방향으로 계산합니다. 예를 들어 Y가 70 ps까지 준비돼야 하고 A에서 Y까지 40 ps가 걸린다면, A에는 늦어도 30 ps까지 신호가 도착해야 합니다.

</details>

경로가 끝나고 timing을 검사하는 지점이 **endpoint**입니다. 지금까지 본 register의 D가 한 예입니다. 같은 D로 오는 경로가 여러 개라면 slack이 가장 작은 경로가 그 D의 통과 여부를 결정합니다. Corner와 mode를 하나씩 짝지은 조건을 **scene**이라고 합니다. 이제 한 scene에서 setup과 hold를 따로 집계해 봅시다.

보고서에서 **가장 심한 위반 한 곳**을 보려면 **worst negative slack(WNS)**을 읽습니다. 모든 endpoint의 slack 중 가장 작은 음수입니다. **전체 부족분**을 보려면 **total negative slack(TNS)**을 읽습니다. 음의 slack을 endpoint당 한 번씩 더한 값입니다. 위반이 없으면 둘 다 0입니다.

**같은 D로 가는 경로 두 개가 모두 늦으면 위반은 몇 곳일까요?** 한 곳입니다. 그림 8의 출력 Y를 register 하나의 D에 연결하고, 그 배선에 10 ps가 걸린다고 합시다. D에서의 마감이 50 ps라면 A를 거쳐 올 때는 20 ps, B를 거쳐 올 때는 5 ps 늦습니다. 두 경우 모두 제때 읽을 수 있으려면 더 늦은 쪽까지 맞춰야 합니다. 그래서 이 D에는 두 값 중 더 작은 −20 ps만 기록합니다.

<figure class="ispd-plot" id="one-endpoint">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/one-endpoint.svg" alt="A와 B를 거치는 경로가 같은 D에 각각 70 ps와 55 ps에 도착할 수 있다. 마감이 50 ps라면 이 D의 setup slack은 −20 ps다." width="540" height="425">
<figcaption>그림 8A. 그림 8의 Y에서 같은 D까지 배선 지연 10&nbsp;ps를 더했습니다. 같은 배선을 지나도 Y에 언제 도착했느냐에 따라 D의 도착 시각이 달라집니다. TNS에는 −20&nbsp;ps만 더합니다.</figcaption>
</figure>

같은 두 slack이 **서로 다른 D**에서 나왔다면 위반은 두 곳입니다. 나머지 endpoint가 모두 통과했다면 WNS는 여전히 −20 ps이지만 TNS는 −20 − 5 = **−25 ps**입니다.

네 endpoint의 setup slack이 [−80, −50, −10, +20] ps라면 WNS는 −80 ps이고 TNS는 −80 − 50 − 10 = −140 ps입니다. 마지막에 남는 20 ps로 다른 곳의 부족분을 메울 수 없으므로 +20은 더하지 않습니다.

첫 번째 값만 40 ps 개선하면 [−40, −50, −10, +20] ps가 됩니다. 이제 두 번째 값인 **−50 ps**가 WNS입니다. WNS는 30 ps만 좋아졌지만 TNS에는 40 ps가 고스란히 반영돼 **−100 ps**가 됩니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/endpoint-slack.svg" alt="A의 slack이 −80 ps에서 −40 ps로 개선되면서 B의 −50 ps가 가장 작은 slack이 된다." width="540" height="515">
<figcaption>그림 9. A의 slack이 40&nbsp;ps 좋아지면 TNS도 40&nbsp;ps 개선됩니다. WNS는 원래 A와 B의 차이였던 30&nbsp;ps만큼만 좋아집니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Endpoint마다 한 번씩만 합산하는 식</summary>

상승과 하강 신호와 clock 사이의 관계, timing 예외를 고려해 검사 대상 경로를 정합니다. Endpoint i에서 그중 가장 작은 slack을 Sᵢ라고 하겠습니다. 0과 Sᵢ 중 작은 쪽을 택하면 여유가 남는 곳은 0으로 계산됩니다.

$$
\begin{aligned}
\mathrm{WNS}&=\min(0,\min_i S_i),\\
\mathrm{TNS}&=\sum_i\min(0,S_i).
\end{aligned}
$$

</details>

[주최 측의 AES 참조 설계][aesr]에서 가장 빠른 조건(BC)만 보면, 앞서 본 일곱 곳의 hold **WNS는 −0.7747 ps**, **TNS는 −2.786 ps**입니다. 부족한 시간을 양수로 표시한 도입부와 달리 보고서에서는 두 값에 음수 부호가 붙습니다. [7절의 계산](#public-data)에서 이 부호를 그대로 씁니다.

보고서에서 slack이 가장 작은 경로 몇 개만 골라 예상 개선량을 더하면 같은 endpoint를 중복해서 셀 수 있습니다. 어떤 경로가 목록에서 빠졌다고 위반이 해소된 것도 아닙니다. 다른 경로의 slack이 더 나빠져 순위가 밀렸을 수도 있습니다. 변경 전후를 endpoint별로 대조해 새로 위반한 곳과 위반이 해소된 곳을 따로 세어야 합니다.

## 4. 회로에서 무엇을 바꿀 수 있을까?
{: #moves }

그림 9에서 endpoint A에 데이터가 40 ps 일찍 도착하자 setup slack이 −80 ps에서 −40 ps로 늘었습니다. A의 위반은 아직 남아 있습니다. 그렇다면 이 경로를 더 빠르게 만들면 될까요? **가장 이른 도착 시각도 앞당겨진다면 hold 여유가 얼마나 남는지부터 확인해야 합니다.** 두 검사를 함께 보면 어떤 경로를 얼마나 앞당기거나 늦춰야 하는지 알 수 있습니다.

[대회 규정][rules]에 따라 데이터 경로에서 할 수 있는 일은 크게 세 가지입니다. 신호를 다시 구동하는 부품(**repeater**)을 넣거나 빼고, 같은 기능의 다른 cell로 교체하거나, 역할이 같은 입력 pin끼리 연결을 맞바꿀 수 있습니다. Repeater 중 buffer는 입력 비트를 그대로 내보내고, **inverter**는 그림 1E의 NOT처럼 0과 1을 뒤집습니다. Inverter를 쓸 때는 **각 수신단**에 원래와 같은 비트가 전달되도록 해야 합니다.

같은 논리 연산을 하는 여러 cell 중 하나를 고르는 일을 **gate sizing**이라고 합니다. 같은 입력에 같은 값을 내는데 왜 속도가 다를까요? 앞의 파형에서는 0에서 1로 바뀌는 순간을 수직선으로 그렸지만, 실제로 전압이 올라가는 데는 시간이 걸립니다. 배선의 전압을 올리려면 전하를 공급하고, 내리려면 전하를 빼내야 합니다. **capacitance**가 클수록 같은 만큼 전압을 바꾸는 데 더 많은 전하가 필요합니다.

Cell 안의 **transistor**는 전압으로 전류의 흐름을 조절하는 스위치입니다. 다른 조건이 같다면 **threshold voltage(VT)**가 낮은 cell은 대체로 부하를 더 빨리 충전하거나 방전합니다. Transistor가 더 일찍 켜지고 켜진 뒤에는 더 많은 전류가 흐르기 때문입니다. 대신 꺼져 있을 때도 흐르는 전류인 **leakage current**가 커질 수 있습니다.

같은 시간에 얼마나 많은 전하를 공급하거나 빼낼 수 있는지는 **drive strength**로 비교합니다. 그림 10의 ×2는 drive strength를 나타내는 등급입니다. ×2라고 해서 지연이 절반으로 줄어드는 건 아닙니다. 얼마나 빨라지는지는 출력에 연결된 배선과 입력 pin의 부하에 따라 달라집니다.

| 변경 | 기대 효과 | 바로 확인할 항목 |
|---|---|---|
| Threshold voltage(VT) 변경 | VT를 낮추면 대체로 지연이 줄고 leakage power가 늘어납니다. | 각 corner의 hold 여유와 정상 동작 조건별 leakage power |
| Drive strength 변경 | Drive strength를 키우면 큰 부하를 더 빨리 충전할 수 있습니다. | 앞단 driver에 부하로 걸리는 input capacitance, cell 폭과 빈자리 |
| Data repeater 추가, 제거, 교체 | 긴 배선을 나누거나 일부 수신단을 별도 net으로 옮깁니다. 작은 buffer로 너무 일찍 도착하는 신호를 늦출 수도 있습니다. | 신호 극성, 각 분기의 transition time, 배치와 배선 공간 |
| 동등한 입력 pin 교환 | 늦게 도착하는 신호를 출력까지 지연이 짧은 pin에 연결합니다. | 각 pin의 capacitance와 배선 공간, 다른 arc의 지연, 교환 전후 모든 출력의 논리적 동등성 |
{: .ispd-rows }

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cell-choice.svg" alt="같은 부하를 구동하는 RVT ×1, LVT ×1, RVT ×2 cell 세 가지를 비교한다." width="540" height="545">
<figcaption>그림 10. 세 cell의 출력에 같은 부하를 연결했습니다. RVT 대신 VT가 낮은 LVT를 쓰면 leakage current가 늘 수 있습니다. Drive strength가 더 큰 cell로 바꾸면 앞단 U가 충전해야 할 input capacitance가 커질 수 있습니다.</figcaption>
</figure>

Cell을 바꾸지 않고도 신호를 앞당길 수 있습니다. 그림 1E의 AND는 두 입력이 모두 1일 때만 1을 내고, NAND는 그 결과를 뒤집습니다. 어느 쪽이든 입력 두 개를 맞바꿔도 출력값이 같습니다. 하지만 내부의 transistor 배치와 pin 모양이 비대칭이면 **입력마다 출력까지 걸리는 시간이 다를 수 있습니다.**

그림 11의 AND에는 90 ps에 도착하는 신호와 70 ps에 도착하는 신호가 있습니다. 입력 A에서 출력까지는 18 ps, B에서는 10 ps가 걸립니다. 두 신호가 gate에 도착하는 시각은 그대로 두고 연결만 바꿔서, 각 경로를 따라 계산한 출력 도착 시각을 비교해 봅시다.

- **교환 전**에는 늦게 오는 신호가 A를 거치므로 90 + 18 = 108 ps, 일찍 오는 신호는 B를 거치므로 70 + 10 = 80 ps입니다.
- **교환 후**에는 늦게 오는 신호가 B를 거치므로 90 + 10 = 100 ps, 일찍 오는 신호는 A를 거치므로 70 + 18 = 88 ps입니다.

일찍 오던 신호가 8 ps 늦어져도 88 ps는 여전히 100 ps보다 이릅니다. 그래서 가장 늦은 도착 시각은 108 ps에서 100 ps로 **8 ps 앞당겨집니다.**

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/pin-swap.svg" alt="AND gate에서 늦게 오는 신호를 입력 A에서 B로 옮기면 출력 도착 시각이 108 ps에서 100 ps로 앞당겨진다." width="540" height="465">
<figcaption>그림 11. 각 입력의 도착 시각에 해당 arc의 지연을 더하고, 두 값 중 큰 쪽을 비교합니다. 실제로 pin을 바꾸면 배선 길이와 input capacitance도 달라질 수 있어 두 입력의 도착 시각부터 다시 계산합니다.</figcaption>
</figure>

모든 입력을 이렇게 바꿀 수 있는 건 아닙니다. 예를 들어 multiplexer는 select pin의 값에 따라 여러 data pin 중 하나를 골라 출력합니다. Select pin과 data pin을 바꾸면 어느 신호를 선택할지 결정하는 입력 자체가 달라집니다. 교환에 앞서 제공된 동등성 정보와 [검사 코드][legality]를 함께 확인합니다.

### Buffer를 하나 더 거치는데도 신호가 빨라지는 이유

처음 센서 예제에서는 buffer를 하나 거치는 시간만큼 신호를 늦췄습니다. 다른 구간에서 걸리는 시간이 그대로라면 gate를 더 거칠수록 늦어지겠지요. 그런데 긴 배선에서 충전 전류가 흐르는 길을 따라가 봅시다. Buffer가 없으면 원래 driver가 배선 전체의 저항을 거쳐 맨 끝까지 충전해야 합니다.

Buffer는 입력에 1이 오면 **전원에서 전하를 공급받아 출력 쪽 배선을 충전합니다.** 덕분에 원래 driver는 앞쪽 배선과 buffer 입력만 충전하면 됩니다. **배선에서 아낀 시간이 buffer 자체의 지연과 부하 변화로 늘어난 시간보다 크면** 신호가 더 빨리 도착합니다.

Driver가 충전해야 하는 **부하** C<sub>L</sub>는 배선의 capacitance와 모든 수신 pin의 input capacitance를 더해 추정할 수 있습니다. 단위는 주로 펨토패럿(fF)을 씁니다. **Fanout**은 수신 pin의 개수입니다. 두 net의 fanout이 같아도 한쪽 배선이 더 길면 그쪽 부하가 더 클 수 있습니다.

그림 12에서 부하가 커지면 **delay**와 **slew**가 모두 늘어납니다. Delay는 입력이 바뀌고 그 변화가 출력에 나타나기까지 걸리는 시간입니다. Slew는 신호 하나의 전압이 두 기준값 사이를 오르거나 내리는 데 걸리는 시간입니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/slew-load.svg" alt="가벼운 부하와 무거운 부하의 상승 파형에서 입출력의 50% 지점 사이가 delay이고 출력의 10%와 90% 지점 사이가 slew다." width="540" height="583">
<figcaption>그림 12. 이 예에서 delay는 입력과 출력이 각각 50%를 지나는 두 시각의 차이입니다. Slew는 출력 하나가 10%에서 90%까지 오르는 데 걸린 시간입니다. 기준 전압은 cell의 특성을 기록한 Liberty 파일마다 다를 수 있습니다.</figcaption>
</figure>

**Liberty** 파일에는 입력 slew와 출력 부하에 따른 각 arc의 지연을 기록한 표가 있습니다. 별도의 표에서 출력 slew를 읽고 배선의 영향까지 반영하면 다음 cell에 들어가는 신호의 slew를 구할 수 있습니다. 앞단에서 부하가 달라지면 다음 cell의 지연까지 다시 계산하는 이유입니다.

<details class="ispd-proof" markdown="1">
<summary>그림 12의 50%와 transistor의 VT는 어떻게 다를까?</summary>

**50%는 시간을 재기 위해 고른 전압**입니다. 예를 들어 공급 전압이 0.8 V라면 0.4 V를 지나는 시각을 표시합니다. 입력이 10 ps에, 출력이 35 ps에 이 선을 통과하면 delay는 25 ps입니다. 같은 출력이 0.08 V에서 0.72 V까지 오르는 데 30 ps가 걸렸다면 그 출력의 10~90% slew는 30 ps입니다.

**VT는 transistor 자체의 특성**입니다. VT가 다른 cell로 교체하더라도 같은 측정 기준으로 delay를 비교해야 교체 효과를 알 수 있습니다.

</details>

<details class="ispd-proof" markdown="1">
<summary>Liberty 표를 함수로 읽는 법</summary>

수신 pin마다 번호 j를 붙이고 각 pin의 input capacitance에 배선의 capacitance까지 더합니다. 아래 식의 f<sub>arc</sub>는 해당 arc에서 출력이 상승하는지 하강하는지에 따라 표를 골라 지연을 찾는다는 뜻입니다. s<sub>in</sub>은 입력 slew입니다. 3절의 s는 clock skew를 가리켰습니다.

$$
\begin{aligned}
C_L&\simeq C_{\rm wire}+\sum_j C_{\mathrm{pin},j},\\
d_{\rm cell}&=f_{\rm arc}(s_{\rm in}, C_L).
\end{aligned}
$$

</details>

그렇다면 배선 중간에 buffer를 넣으면 왜 시간이 줄어들까요? 그림 13에서 지그재그 선은 전류의 흐름을 제한하는 **저항(R)**이고, 짧은 평행선 한 쌍은 **capacitor**입니다. 이 capacitor의 capacitance를 C로 표기했습니다. 균일한 배선에서 **배선 자체의 지연**은 두 값의 곱인 RC에 비례합니다. 배선을 두 배로 늘리면 R과 C가 각각 두 배가 돼 이 지연이 네 배로 늘어납니다.

반대로 한가운데 buffer를 넣어 뒷부분을 따로 구동하면 각 구간의 길이는 절반, 각 구간의 지연은 원래의 1/4이 됩니다. 두 구간을 차례로 지나도 배선 지연은 1/4 + 1/4 = 1/2만 남습니다. 원래 60 ps 걸리던 배선에서 30 ps를 아낀 셈입니다. Buffer와 부하 변화로 20 ps가 더 걸려도 **결국 10 ps 일찍** 도착합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/wire-rc.svg" alt="균일한 배선에 buffer가 없을 때, 중앙에 있을 때, 길이의 4분의 1 지점에 있을 때의 분포 RC 회로다." width="540" height="536">
<figcaption>그림 13. 각 구간 길이를 먼저 제곱한 뒤 배선 지연을 더합니다. Buffer를 하나 쓴다면 한가운데 놓을 때 이 합이 가장 작습니다. 여기서는 buffer 자체의 지연과 pin 부하를 제외했습니다.</figcaption>
</figure>

그런데 [그림 1D](#first-edge)처럼 **신호를 늦춰야 할 때**도 buffer를 쓸 수 있을까요? **짧은 배선에서는 가능합니다.** 원래 지연이 24 ps라면 절반을 줄여도 12 ps만 아낍니다. Buffer와 부하 변화로 똑같이 20 ps가 더 걸린다면 신호는 오히려 8 ps 늦게 도착합니다.

<figure class="ispd-plot" id="buffer-delay">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/buffer-delay.svg" alt="긴 배선에서는 지연이 60 ps에서 50 ps로 줄지만, 짧은 배선에서는 24 ps에서 32 ps로 늘어난다." width="540" height="424">
<figcaption>그림 13A. 파란색은 배선 자체의 지연입니다. 가운데 buffer를 넣으면 양쪽에 원래 지연의 1/4씩 남습니다. 여기에 갈색으로 표시한 20&nbsp;ps를 더하면 위에서는 15 + 20 + 15 = 50&nbsp;ps, 아래에서는 6 + 20 + 6 = 32&nbsp;ps가 됩니다.</figcaption>
</figure>

배선을 바꾸지 않고 buffer 위치만 옮겨 보면 어떨까요? 원래 60 ps가 걸리던 배선에서 buffer와 부하 변화에 드는 시간을 20 ps로 두고, 위치를 한가운데에서 한쪽 끝으로 옮겨 보세요. 배선을 나눠서 아낀 시간이 20 ps보다 작아지면 신호가 오히려 늦게 도착합니다. [3절](#timing)의 b에 해당하는 값은 이 20 ps가 아니라 **전체 지연의 변화량**입니다.

{% include interactive/article-lab.html id="ispd-buffer" %}

<details class="ispd-proof" markdown="1">
<summary>Elmore delay - 배선 한가운데에 자리가 없다면?</summary>

길이의 1/4 지점에만 자리가 있다면 원래 배선 지연의 **5/8**이 남습니다. 가운데에 놓을 때의 **1/2**보다는 크지만 배선에서 3/8을 아낄 수 있습니다.

길이가 ℓ인 균일한 배선에서 단위 길이당 저항을 r, 단위 길이당 capacitance를 c라고 합시다. RC 지연을 근사하는 **Elmore delay**에서 배선 자체의 기여분은 r c ℓ² / 2입니다. 한가운데 buffer를 넣어 길이가 절반인 두 구간을 따로 구동하면 각 구간의 기여분은 r c ℓ² / 8, 합계는 **r c ℓ² / 4**로 줄어듭니다. 가운데가 막혀 있어 전체 길이의 1/4 지점에만 넣을 수 있다면 두 구간의 길이는 ℓ/4와 3ℓ/4가 됩니다. 각각의 길이를 식에 넣어 더하면 **5 r c ℓ² / 16**입니다.

위치만 비교할 때는 각 구간이 전체 길이에서 차지하는 비율을 제곱해 더해도 됩니다. (1/4)² + (3/4)² = 5/8이고, (1/2)² + (1/2)² = 1/2입니다.

</details>

반대로 setup이 부족한데 buffer를 넣을 자리가 없다면, 같은 자리에 들어가는 더 빠른 cell로 바꿔 볼 수 있습니다. 대회에서 쓰는 [ASAP7][asap7] 라이브러리의 2입력 NAND gate에서, 입력 slew를 15 ps, 출력 부하를 4.32 fF로 고정하고 두 cell을 비교해 봅시다. B가 1일 때 A를 1에서 0으로 내리면 Y가 0에서 1로 올라갑니다. A에서 Y까지의 지연은 VT를 낮췄을 때 **느린 조건에서 약 5.34 ps, 빠른 조건에서 약 2.12 ps** 줄어듭니다. 느린 조건에서 setup이 가장 빠듯하고 빠른 조건에서 hold가 가장 빠듯하다면 두 검사에서 주목할 값이 다릅니다.

<details class="ispd-proof" markdown="1">
<summary>실습 - ASAP7의 NAND gate 하나를 바꾸면 몇 ps 빨라질까?</summary>

[동등한 cell 목록][cell-groups]에서 `NAND2x2_ASAP7_75t_R`과 `NAND2x2_ASAP7_75t_L`을 찾아봅시다. 둘 다 입력이 두 개인 NAND이고 공칭 drive strength도 같습니다. 이름이 `_R`로 끝나는 쪽은 regular threshold voltage(RVT), `_L`로 끝나는 쪽은 low threshold voltage(LVT)입니다. NAND는 두 입력이 모두 1일 때만 0을 출력합니다. 따라서 B를 1로 고정하고 A를 1에서 0으로 내리면 출력 Y가 0에서 1로 올라갑니다. 이때 A에서 Y까지의 지연은 `related_pin`이 A인 timing arc의 **cell_rise**에서 읽습니다. 같은 arc의 `rise_transition`은 출력 Y의 상승 slew입니다.

[ASAP7 NLDM 라이브러리][nldm]에서 이름에 `SIMPLE_RVT_SS`와 `SIMPLE_LVT_SS`가 들어간 파일을 엽니다. NLDM은 nonlinear delay model의 약자입니다. 파일명의 `SS`는 느린 조건, `FF`는 빠른 조건을 가리킵니다. 표의 첫 축이 입력 slew(ps), 둘째 축이 출력 부하(fF)인지 template에서 확인합니다. 각 arc에 따로 축 값(index)이 지정돼 있으면 그 값을 씁니다. 입력 slew 15 ps는 10 ps와 20 ps, 부하 4.32 fF는 2.88 fF와 5.76 fF의 정중앙에 있습니다. 이 지점에서 두 축을 따라 선형 보간하면 네 모서리 값의 평균이 됩니다.

| 입력 slew | RVT, 2.88 fF | RVT, 5.76 fF | LVT, 2.88 fF | LVT, 5.76 fF |
|---|---:|---:|---:|---:|
| 10 ps | 21.4107 | 30.8339 | 17.2274 | 24.7196 |
| 20 ps | 24.9434 | 34.3372 | 20.3672 | 27.8371 |
{: .ispd-matrix }

표의 수치는 출력이 상승할 때의 지연이며 단위는 ps입니다. 느린 SS 조건에서 RVT를 LVT로 바꾸면 지연은 약 27.8813 ps에서 22.5378 ps로 **5.3435 ps** 줄어듭니다. 파일명에 `SIMPLE_RVT_FF`와 `SIMPLE_LVT_FF`가 들어간 두 표에서 같은 입력 slew와 부하로 계산하면 15.0301 ps에서 12.9096 ps로 **2.1205 ps** 줄어듭니다. 다른 지연이 그대로라면 SS에서 setup 여유는 약 5.3 ps 늘고 FF에서 hold 여유는 약 2.1 ps 줄어듭니다. 같은 arc와 전이를 거치는 짧은 경로가 있다면 SS에서도 hold 여유가 약 5.3 ps 줄어듭니다. 그래서 모든 corner에서 hold를 확인합니다. 실제로는 corner에 따라 입력 slew가 다르고, cell의 input capacitance가 달라지면 앞단 driver에서부터 다시 계산해야 합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/nand-grid.svg" alt="B가 1인 NAND2에서 입력 slew 15 ps, 출력 부하 4.32 fF에 해당하는 지점을 RVT와 LVT 지연표에 각각 표시했다." width="540" height="580">
<figcaption>그림 14. B를 1로 고정하면 A가 내려갈 때 Y가 올라갑니다. 구하려는 지점이 SS 표에서 두 행과 두 열의 정중앙에 있어 네 값에 같은 가중치를 줍니다.</figcaption>
</figure>

</details>

이번에는 [3절](#timing)에서 제안한 대로 한쪽 가지만 늦춰 봅시다. 그림 15는 그림 3과 다른 회로입니다. Cell U의 출력 `U/Y`가 flip-flop F의 입력 `F/D`와 논리 gate G의 입력 `G/A`에 연결돼 있습니다. F/D에는 데이터가 너무 일찍 도착해 hold를 위반하지만, G/A를 지나는 경로는 setup 여유가 거의 없습니다. 두 갈래로 나뉘기 전에 신호를 늦추면 G를 지나는 경로까지 늦어져 setup을 위반할 수 있습니다.

그래서 F/D 쪽에만 buffer를 넣습니다. 그런데 **연결을 그대로 둔 G/A에 신호가 더 일찍 도착할 수 있습니다.** U가 F의 입력을 직접 충전할 필요가 없어지기 때문입니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/branch.svg" alt="변경 전에는 U가 F와 G를 한 net으로 구동합니다. 변경 후에는 buffer 출력이 새 net으로 F에 연결되고 G는 U에 남습니다." width="540" height="438">
<figcaption>그림 15. U/Y와 G/A의 연결은 그대로 두고 F/D만 buffer 뒤로 옮겼습니다. G를 구동하는 cell은 같지만 n₁의 부하가 달라져 G에 신호가 도착하는 시각도 바뀔 수 있습니다.</figcaption>
</figure>

처음에 U가 감당하던 부하는 배선 15 fF, F 입력 8 fF, G 입력 2 fF를 합쳐 25 fF입니다. 변경 후에는 배선 9 fF, G 입력 2 fF, buffer 입력 3 fF만 남아 14 fF가 됩니다. G/A에 신호가 일찍 도착하면 그쪽의 setup에는 도움이 되지만, G를 지나 값을 저장하는 곳에서 새 hold 위반이 생길 수 있습니다.

<figure class="ispd-plot" id="branch-load">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/branch-load.svg" alt="원래 U가 충전하던 25 fF가 U의 14 fF와 buffer의 14 fF로 바뀐다. 새 buffer의 입력 3 fF만큼 총부하가 증가한다." width="540" height="440">
<figcaption>그림 15A. 각 막대는 왼쪽에 적힌 cell이 충전해야 하는 부하입니다. 회색 배선의 합은 9 + 6 = 15&nbsp;fF로 그대로입니다. 초록색 F/D의 8&nbsp;fF는 buffer가 맡고, U가 충전할 갈색 입력 3&nbsp;fF가 새로 생겼습니다.</figcaption>
</figure>

U의 부하가 줄었으니 전력도 줄까요? **두 net을 합치면 오히려 충전에 드는 전력이 12% 늘어납니다.** F의 입력 8 fF와 배선 6 fF는 여전히 충전해야 합니다. 이제 buffer가 그 일을 맡고, U는 새로 생긴 buffer 입력 3 fF까지 충전합니다. 두 출력이 충전하는 부하는 14 + 6 + 8 = 28 fF입니다. 전압과 초당 충전 횟수가 같으면 이 **switching power**는 부하에 비례하므로 증가율은 **28 / 25 − 1 = 12%**입니다.

이 증가율은 바꾼 배선 두 개에만 해당합니다. 칩 전체의 **dynamic power**를 구하려면 다른 net을 충전하는 전력과 각 cell 안에서 transistor가 켜지고 꺼질 때 쓰는 전력도 더해야 합니다. 신호가 바뀌지 않을 때도 조금씩 새는 전류 때문에 **leakage power**가 발생합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cell-power.svg" alt="출력이 상승할 때 VDD가 부하를 충전하고, 출력이 1로 유지될 때도 작은 전류가 접지로 흐를 수 있다." width="540" height="532">
<figcaption>그림 16. 출력이 올라갈 때는 전원에서 부하로 전하가 이동합니다. 전압이 안정된 뒤에도 leakage current는 흐를 수 있습니다. 한 출력에서 두 전류가 흐르는 경로를 나눠 그렸습니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Switching power와 leakage power 계산하기</summary>

한 cycle 동안 신호가 0에서 1로 바뀌는 평균 횟수를 α, clock 주파수를 f, 공급 전압을 V<sub>DD</sub>라고 하겠습니다. 부하를 한 번 충전할 때 전원에서 공급하는 에너지는 약 C<sub>L</sub>V<sub>DD</sub>²입니다. 여기에 초당 충전 횟수 αf를 곱하면 전력이 됩니다. Leakage power는 공급 전압에 leakage current I<sub>leak</sub>를 곱해 구합니다.

가령 공급 전압이 0.8 V이고 주파수가 1.25 GHz인 회로에서 신호가 매 cycle마다 0과 1을 번갈아 오간다고 합시다. 0 → 1 → 0으로 두 cycle이 지나야 전원에서 한 번 충전하므로 α = 1/2입니다. 25 fF를 충전할 때의 평균 전력은 0.5 × 25 × 0.8² × 1.25 = **10 µW**입니다. 두 net에 똑같은 패턴이 나타난다면 28 fF의 합산 전력은 **11.2 µW**입니다. 여기서는 fF와 GHz를 곱했으므로 단위에 10⁻¹⁵ × 10⁹ = 10⁻⁶이 붙습니다.

$$
\begin{aligned}
P_{\rm switch}&\simeq \alpha C_L V_{DD}^2 f,\\
P_{\rm leak}&\simeq V_{DD} I_{\rm leak}.
\end{aligned}
$$

</details>

### PPA 관점에서 보면 어떤 buffer를 골라야 할까?
{: #ppa }

그림 15의 F/D에는 **작은 buffer가 적합합니다.** F/D의 가장 이른 도착과 가장 늦은 도착이 [3절 실습](#timing)과 같다고 합시다. 주기가 800 ps(1.25 GHz), skew가 40 ps일 때 setup slack은 +30 ps, hold slack은 −10 ps입니다. 가장 이른 도착과 가장 늦은 도착을 같은 만큼 늦춘다고 합시다. Hold를 맞추려면 적어도 10 ps를 더해야 하고 setup을 지키려면 30 ps를 넘지 않아야 합니다. 이 예에서 배선과 부하 변화까지 반영하면 경로 지연은 작은 buffer를 넣었을 때 20 ps, drive strength가 큰 buffer를 넣었을 때 8 ps 늘어납니다. 작은 쪽만 이 범위에 듭니다.

전력, 성능, 면적을 묶어 **PPA(Power, Performance, Area)**라고 합니다. 이때 성능은 한 경로의 속도만으로 판단하기 어렵습니다. 가령 작은 buffer를 넣고 F/D의 setup 여유가 10 ps 남았다고 합시다. F/D만 보면 주기를 800 ps에서 790 ps까지 줄일 수 있습니다. 그런데 같은 clock을 받는 다른 경로의 setup 여유가 3 ps라면 어떨까요? 그 경로 때문에 **797 ps보다 짧은 주기는 쓸 수 없습니다.** F/D만 더 빠르게 만들어도 이 한계는 그대로입니다.

주파수는 주기의 역수입니다. **800 ps마다 한 번**이면 1초에 약 12억 5천만 번, 즉 1.25 GHz입니다. 한 cycle에 처리하는 일이 일정하다면 주기를 줄일수록 초당 처리량이 늘어납니다. 동시에 같은 부하를 더 자주 충전하므로, 전압과 cycle당 전환 횟수가 같아도 switching power가 증가합니다. 대회에서는 주기를 바꿀 수 없으므로 주어진 주기에서 setup과 hold를 맞추면서 전력을 얼마나 아낄 수 있는지 따집니다.

<details class="ispd-proof" markdown="1">
<summary>Clock 주기를 늘려도 hold 위반이 남는 이유</summary>

[3절의 한 cycle 모형](#timing)에서 s는 clock skew이고 데이터 전달에는 최소 *d*<sub>min</sub>, 최대 *d*<sub>max</sub>만큼 시간이 걸립니다. 다음 edge 전에는 setup에 필요한 *U*<sub>s</sub>를, 이번 edge 뒤에는 hold에 필요한 *U*<sub>h</sub>를 확보해야 합니다. 두 slack이 모두 0 이상이어야 한다는 조건을 정리하면 다음과 같습니다.

$$
\begin{aligned}
\text{Setup}\quad & T \ge d_{\max}+U_s-s,\\
\text{Hold}\quad & d_{\min}\ge s+U_h.
\end{aligned}
$$

같은 clock을 쓰는 경로마다 setup을 만족하는 최소 주기를 구해 봅시다. 그중 가장 큰 값이 이 clock의 주기를 얼마나 줄일 수 있는지 결정합니다. 다른 경로의 지연만 줄여서는 이 한계를 바꿀 수 없습니다. 둘째 식에는 T가 없으므로 주기를 늘려도 hold 위반은 남습니다.

</details>

그림 17에서는 어느 buffer를 쓰느냐에 따라 달라지는 timing과 부하, 필요한 자리를 한눈에 비교할 수 있습니다. Drive strength가 큰 쪽은 F/D의 부하를 더 빨리 충전하기 때문에 이 예에서는 오히려 hold를 맞추기 어렵습니다.

<figure class="ispd-plot" id="ispd-ppa-tradeoff">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/ppa-tradeoff.svg" alt="작은 buffer는 setup과 hold 여유가 각각 10 ps이고 두 칸을 차지한다. Drive strength가 큰 buffer는 네 칸을 쓰고 setup 여유는 22 ps지만 hold는 2 ps 부족하다. 두 net의 부하 합은 각각 28 fF와 30 fF다." width="540" height="602">
<figcaption>그림 17. 위쪽에서 두 slack이 모두 0 이상인 후보는 작은 buffer뿐입니다. 아래쪽 막대는 원래 net과 새 net의 부하를 합친 값이고, 갈색 칸은 buffer를 놓는 데 필요한 site입니다.</figcaption>
</figure>

- **Performance** - 작은 buffer를 쓰면 setup과 hold에 각각 10 ps가 남습니다. Drive strength가 큰 쪽은 setup 여유가 30 − 8 = 22 ps지만 hold는 2 ps 부족합니다. 이 경로에서는 setup 여유 30 ps 중 20 ps를 써서 hold를 맞추는 편이 낫습니다.
- **Power** - 작은 buffer를 쓸 때 두 net의 부하 합계는 앞서 구한 28 fF입니다. Drive strength가 큰 buffer의 input capacitance가 3 fF 대신 5 fF라면 합계가 30 fF가 됩니다. 전압과 전환 빈도가 같을 때 원래 25 fF에 비해 작은 쪽은 12%, 큰 쪽은 20% 더 많은 switching power를 씁니다.
- **Area** - 높이가 같은 작은 buffer와 큰 buffer가 한 row에서 각각 두 칸과 네 칸을 차지한다고 합시다. 칩의 크기는 고정돼 있으므로 큰 쪽을 쓰면 주변에 남는 자리가 두 칸 줄어듭니다. 자리가 부족해 이웃 cell을 옮기면 배선 길이가 달라져 다른 경로의 timing까지 바뀔 수 있습니다.

Setup 여유가 충분하다면 전력과 면적을 줄일 기회도 생깁니다. 작은 cell로 교체하면 면적과 앞단 부하를 줄일 수 있고, 크기는 같고 VT가 더 높은 cell을 쓰면 leakage를 낮출 수 있습니다. 그림 15에서 F/D만 바꿔도 G/A를 확인해야 했듯이, 교체한 cell을 지나는 경로와 그 앞단 driver를 공유하는 다른 경로까지 다시 검사해야 합니다.

<details class="ispd-proof" markdown="1">
<summary>그림의 연결을 DEF와 Verilog에 옮기는 순서</summary>

1. 설계 데이터베이스에서 driver와 모든 load, pin 방향, 신호 종류와 cell 상태를 읽습니다. 계층 구조와 특수문자가 들어간 이름은 parser로 처리합니다. 이름 중간의 점이 항상 pin을 구분하는 표시는 아닙니다.
2. 바꾸려는 곳이 data net인지 확인합니다. 사용할 수 있는 master인지, buffer의 방향과 site, 폭이 배치 조건에 맞는지 확인한 뒤 기존 연결을 기록합니다.
3. 그림 15에서는 F/D만 떼어 냅니다. Buffer 입력은 n₁에, buffer 출력과 F/D는 새로 만든 n₂에 연결합니다. G의 입력은 n₁에 남깁니다. Inverter를 썼다면 영향을 받는 경로마다 반전 횟수의 홀짝을 확인합니다.
4. Row 안에서 적법한 위치를 찾습니다. 빈칸처럼 보여도 blockage가 있거나 cell을 넣기에 폭이 좁을 수 있습니다. Legalization 뒤에는 site 정렬, row 방향, 전원선, 겹침과 이동량을 확인합니다.
5. 같은 상태에서 DEF와 Verilog를 쓰고 둘을 다시 읽습니다. 바뀐 net마다 driver와 load 집합이 예상과 맞는지, 보호된 데이터 입력마다 원래 논리 신호가 도달하는지 검사합니다. 논리식만 비교하면 clock sink가 움직인 것은 놓칠 수 있습니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/polarity.svg" alt="분기 앞과 F 쪽에 inverter를 하나씩 놓으면 G에는 반전된 값이 간다. 두 개 모두 F 쪽에 놓으면 두 입력 모두 원래 값을 받는다." width="540" height="442">
<figcaption>그림 18. 회로 전체에 inverter가 두 개 있어도 한쪽에는 반전된 값이 갈 수 있습니다. G까지 따라가 보면 위쪽 회로는 inverter를 한 번 지나고 아래쪽 회로는 한 번도 지나지 않습니다.</figcaption>
</figure>

</details>

### 바꿔도 되는 부분과 그대로 둬야 하는 부분

칩 전체(**die**)에서 주로 cell을 배치하는 안쪽 영역을 **core**라고 합니다. Buffer를 넣으려면 이 안에서 이미 설계된 큰 회로 블록(**macro**)과 배치 금지 구역(**blockage**)을 피해 빈자리를 찾아야 합니다. Die와 core의 경계, 입출력 단자(I/O), macro, 배치 금지 구역, 전원망, 배선 자원과 보호 대상은 바꿀 수 없습니다.

그림 15의 F가 보호된 register라면 clock 입력과 데이터 입력을 구분해야 합니다. Clock tree는 cell의 종류와 위치부터 연결과 clock을 받는 pin(**clock sink**)까지 그대로 둡니다. 데이터 입력에서는 [검사기가 원래 신호의 출처와 극성을 추적합니다][protected]. 그래서 register 자체를 그대로 둔 채 허용된 repeater를 거쳐 같은 값이 들어오게 할 수 있습니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/legal-site.svg" alt="세 칸짜리 buffer가 둘째 행에서는 U4와 겹치지만 셋째 행 4~6번 자리에는 들어간다. 고정된 clock cell과 배치 금지 영역도 표시했다." width="540" height="514">
<figcaption>그림 19. 이 배치 예에서는 폭이 세 site인 buffer를 씁니다. 둘째 행에서는 U4와 겹치지만 셋째 행에는 연속해서 세 칸이 비어 있습니다. 행의 방향과 전원선 위치도 확인해야 합니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>교체할 master가 허용되는지 이름과 동등 그룹으로 확인하기</summary>

[검사 코드][blocked]는 새로 넣거나 교체할 master의 이름이 `*x1p*_ASAP7*`, `*xp*_ASAP7*`, `SDF*`, `ICG*` 중 하나에 해당하면 변경을 거부합니다. 원래 cell과 같은 동등 그룹에 속해 있어도 이 검사를 통과해야 합니다. 이미 입력에 있는 cell은 이 목록에 나온다는 이유로 지우면 안 됩니다. Gate cloning과 일반적인 논리 구조 변경도 [허용 범위 밖입니다][cloning].

</details>

**어느 cell을 어떻게 바꿀지는 참가자가 직접 구현한 알고리즘으로 결정해야 합니다.** 주최 측은 OpenROAD의 OpenDB, OpenSTA, global routing, 기생 성분 추정, 배치를 정리하는 detailed placement 등의 [사용을 허용합니다][clarify]. 주최 측이 참조 설계를 만들 때 쓰는 **Resizer**의 최적화 기능은 참가자가 호출할 수 없습니다. Tcl, Python binding, C++ wrapper 등 어떤 경로로든 `repair_design`과 `repair_timing`을 포함한 최적화 기능을 직접 또는 간접으로 호출하면 안 됩니다. 원본을 그대로 돌려주거나 설계별 정답을 저장해 뒀다가 재생하는 방식도 허용되지 않습니다.

이제 그림 17의 작은 buffer를 놓을 두 칸을 찾고 연결도 확인했습니다. 남은 문제는 전압이나 온도가 달라져도 F/D에 여전히 10 ps의 hold 여유가 있을지입니다.

## 5. 하나의 회로를 세 가지 또는 여섯 가지 조건에서 검사하는 이유
{: #scenes }

**여유가 10 ps였던 경로가 오히려 2 ps 모자랄 수 있습니다.** [그림 17](#ispd-ppa-tradeoff)의 회로를 그대로 두고도 이런 차이가 나는 이유는 무엇일까요? 같은 규격의 transistor도 제조 과정에서 특성이 조금씩 달라집니다. 같은 칩에서도 공급 전압과 온도에 따라 부하를 충전하는 데 걸리는 시간이 달라집니다. STA에서는 공정 특성(process), 전압(voltage), 온도(temperature)를 조합해 그 조건에 맞는 지연을 계산합니다. 이 PVT 조합 하나가 **corner**입니다.

[라이브러리 목록][libraries]에서 빠른 **BC**(best case)는 `FF`, 보통인 **TC**(typical case)는 `TT`, 느린 **WC**(worst case)는 `SS` 파일을 씁니다. 4절의 NAND 예제에서 같은 교체로 2.12 ps를 단축한 쪽이 BC, 5.34 ps를 단축한 쪽이 WC입니다.

그림 17의 **hold slack +10 ps**가 TC에서 나온 값이라고 가정해 봅시다. [그림 1D](#first-edge)처럼 보내는 쪽에 clock이 도착한 순간을 0 ps로 둡니다. 받는 쪽은 40 ps에 0을 읽습니다. 그 뒤로 35 ps 동안 입력을 유지해야 하므로 F/D는 **75 ps까지** 0이어야 합니다. TC에서는 75 + 10 = 85 ps에 1로 바뀝니다. 여기서는 75 ps라는 경계는 그대로 두고 corner에 따라 데이터가 도착하는 시각만 바꿔 봅시다.

<figure class="ispd-plot" id="corner-arrivals">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/corner-arrivals.svg" alt="같은 F/D 입력이 BC에서 73 ps, TC에서 85 ps, WC에서 93 ps에 0에서 1로 바뀐다. BC에서만 75 ps보다 이르다." width="540" height="386">
<figcaption>그림 19A. 각 행은 같은 입력을 서로 다른 조건에서 계산한 파형입니다. 75&nbsp;ps 근처만 확대했습니다. 점선까지 0을 유지해야 하는데 BC에서는 2&nbsp;ps 일찍 1이 됩니다. TC와 WC에는 각각 10&nbsp;ps와 18&nbsp;ps의 여유가 있습니다.</figcaption>
</figure>

TC에서 85 ps에 도착하던 데이터가 BC에서 12 ps 빨라지면 hold slack은 73 − 75 = **−2 ps**입니다. BC의 ‘best’는 cell이 빠르다는 뜻입니다. 빠를수록 hold에는 불리할 수 있습니다. 실제로는 clock tree의 지연과 flip-flop의 요구 시간도 달라질 수 있으므로 corner마다 경계를 다시 구합니다.

이 경로에 [4절](#moves)에서 본 NAND도 있다고 가정해 봅시다. 그때와 같은 부하와 입력 slew에서 RVT를 LVT로 바꾸면 지연이 BC에서는 약 2.12 ps, WC에서는 약 5.34 ps 줄어듭니다. TC에서는 3.50 ps 줄어든다고 가정합니다. **회로는 하나입니다.** NAND를 한 번 교체하면 세 corner 모두에서 새 cell의 특성으로 timing을 다시 계산해야 합니다. Hold 기준 시각을 75 ps로 두고 두 cell을 비교한 뒤, 83 ps로 바꿔 보세요. TC에서 신호가 도착하는 시각은 85 ps에서 81.50 ps로 바뀝니다. 어느 설정에서 hold 위반이 생기나요?

{% include interactive/article-lab.html id="ispd-corners" %}

온도와 전압이 같아도 칩이 무엇을 하는지에 따라 검사할 clock과 경로가 달라집니다. 이런 동작 방식을 **mode**라고 합니다. Corner 하나와 mode 하나를 짝지으면 **scene**이 됩니다. 평소처럼 회로를 쓰는 functional mode만 있으면 세 corner에 걸쳐 scene이 세 개입니다. Scan 설계는 각 corner에서 시험용 mode도 검사하므로 scene이 여섯 개입니다.

아래 표에서 AES와 AES scan은 별개의 설계입니다. **한 설계 안에서는 모든 scene에 같은 DEF와 Verilog netlist를 씁니다.** 따라서 BC에서만 buffer를 하나 더 넣을 수는 없습니다.

[공개 설계 여섯 개][bench]는 모두 [ASAP7][asap7]의 7.5-track standard cell을 씁니다. ASAP7은 7 nm 공정을 가정해 회로를 설계하고 분석할 수 있도록 만든 연구용 설계 자료 모음입니다. 7.5-track은 배선 중심선 사이의 간격을 단위로 나타낸 cell 높이입니다. [대회 설명서 5절][rules]에서 가져온 instance 수는 설계에 배치한 cell의 개수이고, utilization은 배치 공간에서 cell이 차지하는 비율입니다. 마지막 열의 clock 주기는 BC / TC / WC 순서입니다.

| 설계 | Instance 수 | Utilization | Hold uncertainty (ps) | 주기 (ps) |
|---|---:|---:|---:|---|
| `aes` | 15,343 | 50% | 55 | 248 / 308 / 429 |
| `aes/scan` | 15,362 | 50% | 55 | 248 / 308 / 429 |
| `jpeg` | 56,061 | 65% | 35 | 407 / 550 / 770 |
| `jpeg/scan` | 56,199 | 65% | 35 | 407 / 550 / 770 |
| `nyuzi` | 337,874 | 55% | 50 | 787 / 1,012 / 1,444 |
| `coralnpu` | 1,300,007 | 70% | 50 | 1,358 / 1,850 / 2,779 |
{: .ispd-rows }

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/corners.svg" alt="공개 AES의 clock 주기는 BC 248 ps, TC 308 ps, WC 429 ps다. 세 파형을 같은 시간 축척으로 그렸다." width="540" height="348">
<figcaption>그림 20. 공개 AES의 제약 조건에 맞춰 연속한 두 상승 edge 사이의 간격을 그렸습니다. Corner가 달라지면 cell 지연과 함께 clock 주기도 확인해야 합니다.</figcaption>
</figure>

첫 행의 AES를 보면 clock의 두 상승 edge 사이가 BC에서는 248 ps, WC에서는 429 ps입니다. BC에서는 cell이 빨라지지만 데이터를 전달할 시간도 181 ps 짧아집니다. 어느 쪽에서 setup 여유가 더 큰지는 두 주기와 각 경로의 지연을 함께 봐야 알 수 있습니다. 각 scene에서 setup과 hold를 모두 검사하는 이유입니다.

그림 19A에서 왜 **75 ps**까지 이전 값을 유지해야 했을까요? 받는 쪽에 clock이 도착하는 시각은 40 ps이고, 그 뒤에도 flip-flop의 hold time인 **35 ps** 동안 입력을 유지해야 하기 때문입니다. 여기서는 clock uncertainty를 0으로 뒀습니다. 반면 AES의 **55 ps**는 flip-flop의 hold time이 아닙니다. 두 지점의 clock 도착 시각 차이가 예상과 다를 수 있어서 그만큼 여유를 더 둔 겁니다.

표의 **hold uncertainty**와 채점기의 **10 ps 허용치**는 쓰이는 단계가 다릅니다. 같은 clock edge가 양쪽에 똑같이 늦게 도착하면 도착 시각의 차이는 그대로입니다. AES의 경우 STA는 cell 라이브러리에서 읽은 hold time에 55 ps를 더해 입력을 언제까지 유지해야 할지 계산합니다. 공개 설계의 uncertainty는 setup에 0 ps, hold에 35~55 ps입니다. 채점기는 이렇게 구한 **hold WNS**에 10 ps의 허용치를 적용해 감점을 정합니다. 이 10 ps는 회로가 지켜야 할 시간이 아닙니다. Hold 제약에 더하면 slack을 실제보다 10 ps 작게 계산하게 됩니다.

### Scan에서 달라지는 것

완성한 칩을 검사하려면 내부 register에 원하는 값을 넣고 계산 결과를 꺼내 봐야 합니다. 그런데 칩 바깥의 단자만으로는 수많은 내부 register에 하나씩 접근하기 어렵습니다. 그래서 **scan** 설계에서는 각 scan register에 평소 쓰는 입력 D 외에 비트를 차례로 받아들이는 직렬 입력 SI를 둡니다. 두 경로는 모두 칩에 만들어 두고, 시험 중에 SI를 선택하면 register들이 한 줄로 이어진 **scan chain**처럼 동작합니다.

1. **Shift in**. 각 register 앞의 선택 회로(multiplexer)가 SI를 고릅니다. Clock이 한 번 들어올 때마다 시험용 비트가 한 칸씩 이동합니다.
2. **Capture**. 평소에 쓰는 입력 D를 골라 논리 회로의 계산 결과를 register에 저장합니다.
3. **Shift out**. 다시 SI를 고르고 clock을 보내며 저장된 결과를 차례로 꺼내 예상한 값과 비교합니다.

Shift 중에는 [그림 1C](#two-samples)처럼 한 register가 scan chain에서 다음 순서인 register로 값을 보냅니다. 칩 위에서 두 register가 꼭 붙어 있는 것은 아닙니다. 평소에 거치던 gate 여러 개를 건너뛰므로, 같은 clock skew에서도 새 데이터가 너무 빨리 도착할 수 있습니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/scan-chain.svg" alt="Scan multiplexer가 combinational logic를 거친 D 입력과 앞 register에서 바로 오는 SI 입력 중 하나를 선택한다." width="540" height="538">
<figcaption>그림 21. Shift mode에서는 앞 register의 Q가 combinational logic을 거치지 않고 scan chain의 다음 register로 전달됩니다. 데이터가 워낙 빨리 도착해서 clock skew가 작아도 hold 조건을 어길 수 있습니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Shift 중에 1이 두 칸을 한꺼번에 지나가면 어떤 문제가 생길까?</summary>

왼쪽부터 A, B, C 순으로 연결한 scan chain을 생각해 봅시다. 세 출력이 모두 0일 때 맨 왼쪽에 1, 0, 0을 차례로 넣습니다. 각 edge에서 B는 직전 A를, C는 직전 B를 읽습니다.

| Shift | 입력 | A B C |
|---|---:|---|
| 시작 | - | `000` |
| 첫 번째 | 1 | `100` |
| 두 번째 | 0 | `010` |
| 세 번째 | 0 | `001` |
{: .ispd-compact }

첫 edge에서 B가 A의 새 값까지 읽어 `110`이 됐다고 합시다. 다음 두 번은 정상적으로 옮겨도 `011`, `001`이 됩니다. 마지막 상태는 표와 같은데 무엇을 잃었을까요? **세 번째 edge 직전에 C에서 꺼내는 비트**를 보세요. 두 번째 shift를 마친 뒤 C의 값은 표에서처럼 0이어야 하지만, 이 경우에는 1입니다. 원래 A에 있던 0이 새 값 1로 대체된 것입니다. Hold 위반이 있으면 이런 오류가 생길 수 있습니다.

시험용 clock을 느리게 하면 다음 edge는 늦어집니다. 하지만 지금 A가 내보낸 값이 지금 B가 읽을 값을 덮어쓰는 문제는 같은 edge에서 일어납니다. 두 register 사이의 skew와 데이터 지연이 그대로라면 주기만 늘려도 hold 여유는 그대로입니다.

</details>

[Scan 설계][scan]에는 각각 chain이 네 개씩 있습니다. Scan flip-flop은 AES에 총 562개, JPEG에 총 4,325개입니다. 각 mode에서 어떤 경로를 검사할지는 **SDC**(Synopsys Design Constraints) 파일에 적혀 있습니다.

- `scan_enable=0`이면 SI에서 끝나는 경로를 검사에서 제외합니다.
- `scan_enable=1`이면 test clock에 맞춰 비트를 옮깁니다. 이때 test SDC는 D에서 끝나는 functional 경로를 제외합니다.

가령 `BC`와 `BC_test`는 둘 다 빠른 corner입니다. 두 scene을 대조하면 같은 register가 평소에 D로 받는 데이터와 시험 중에 SI로 받는 데이터 중 어느 쪽이 너무 일찍 도착하는지 가려낼 수 있습니다.

두 mode에서 생긴 위반은 점수에 어떻게 반영될까요? Scan 설계에서 **hold는 여섯 scene 모두** 점수에 들어갑니다. Setup과 전력, **ERC**(electrical rule checking)는 functional scene 세 개만 반영합니다. ERC는 slew, load capacitance, 한 출력에 연결된 입력 수(fanout)가 각각 한도를 넘는지 검사합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/scan.svg" alt="Setup, power, ERC의 가중치는 functional scene별로 3분의 1이다. Hold의 가중치는 여섯 scene에 각각 6분의 1씩이다." width="540" height="421">
<figcaption>그림 22. Scan 설계에 적용하는 잠정 가중치입니다. Setup 열이 0인 test scene도 hold 계산에 들어갑니다. Functional mode만 있는 설계라면 네 열 모두 corner별 가중치가 1/3입니다.</figcaption>
</figure>

예를 들어 한 functional scene에서 가중치를 곱하기 전 hold 감점이 0.30점이라고 해 봅시다. Functional mode만 있는 설계에서는 0.30 / 3 = 0.10점을 잃습니다. Scan 설계에서는 같은 감점이 0.30 / 6 = 0.05점으로 줄어듭니다. 그런데 한 test scene에서 0.60점의 감점이 더 생기면 두 scene을 합쳐 (0.30 + 0.60) / 6 = **0.15점**을 잃습니다. Functional mode만 분석하면 두 번째 감점을 놓칩니다.

<details class="ispd-proof" markdown="1">
<summary>입력 디렉터리에서 단위와 조건을 확인하는 순서</summary>

| 파일 | 확인할 내용 |
|---|---|
| `benchmark.json`, `geometry.json` | Top module과 공정, 배치 정보. 설계를 만들 때의 주기와 평가할 때의 주기가 함께 적혀 있으면 SDC와 대조합니다. |
| `input.def`, `input.v` | DEF의 instance 위치와 방향, net, port를 Verilog의 논리 연결과 맞춰 봅니다. |
| Technology LEF와 cell LEF | LEF(Library Exchange Format)에 적힌 track, layer, site, cell 외곽과 배선 금지 영역, pin 형상을 확인합니다. 전기적 특성, 전력, 논리 모델은 Liberty에 있습니다. |
| `mcmm.tcl`, `sdc/` | 활성화된 scene, clock 정의, propagated clock, case analysis, uncertainty와 예외를 확인합니다. |
| `rc.tcl` 또는 플랫폼 RC | Corner별 배선 특성입니다. Nyuzi의 capacitance 배율은 0.9 / 1 / 1.1입니다. |
| `macros/` | Nyuzi와 Coral NPU의 hard macro에 필요한 LEF와 Liberty가 들어 있습니다. |

[OpenSTA는 처음 읽은 Liberty 파일을 기준으로 단위를 정합니다][units]. Standard cell의 Liberty(ps, fF)를 먼저 읽고 그 뒤에 macro의 Liberty(ns, pF)를 읽습니다. 여기서는 순서를 잘못 지정한 뒤 SDC에 `set_units`를 넣어도 단위가 바로잡히지 않습니다. Slew를 재는 구간도 macro는 20-80%, standard cell은 10-90%로 다릅니다. 이 변환은 timing engine에 맡깁니다.

Timing 예외는 mode별로 확인합니다. Nyuzi와 Coral NPU에서는 입력 port에서 출발하거나 hard macro 입력에서 끝나는 경로의 hold를 검사하지 않습니다. AES scan의 test mode에서는 입력 port에서 시작하는 경로를 hold 검사에서 제외합니다. 이 예외를 setup까지 확대하면 안 됩니다. Scan chain 정보는 원인을 분석할 때 유용합니다. 평가기는 실제 회로와 제약 조건을 읽어 timing을 계산합니다.

</details>

이제 한 scene의 감점에 얼마의 가중치를 곱하는지 알았습니다. 다음 절에서는 그 가중치를 곱하기 전, STA가 보고한 ps 단위의 위반이 어떻게 점수로 바뀌는지 계산해 봅시다.

## 6. 1 ps를 개선하면 몇 점을 얻을까?
{: #score }

**같은 1 ps라도 hold WNS가 −12 ps에서 −11 ps로 좋아지면 약 0.03333점, −9 ps에서 −8 ps로 좋아지면 0점**입니다. Functional mode만 있는 설계의 세 scene 중 하나를 골라 hold WNS 항만 계산한 값입니다. 왜 차이가 날까요? 채점기는 위반 폭 가운데 10 ps를 넘는 부분에만 감점을 매깁니다.

−12 ps에서 −11 ps로 바뀌면 초과분이 2 ps에서 1 ps로 줄어듭니다. 줄어든 1 ps를 허용치 10 ps로 나누고 [scene 가중치][config] 1/3을 곱하면 (1 / 10) × (1 / 3) ≈ 0.03333점입니다. −9 ps와 −8 ps는 둘 다 허용치 안에 있어 처음부터 되찾을 점수가 없습니다.

앞서 본 scan 설계에서는 hold 가중치를 여섯 scene에 똑같이 나눕니다. 한 scene에서만 −12 ps를 −11 ps로 개선하면 (1 / 10) × (1 / 6) ≈ **0.01667점**으로 이득이 절반입니다. 두 계산 모두 분모의 작은 보정값은 생략했습니다.

여기서 1 ps는 **그 scene의 WNS가 좋아진 양**입니다. 세 scene을 검사하는 설계에서 한 scene의 hold slack이 가장 나쁜 두 곳을 보겠습니다. 두 값이 −12 ps와 −11.8 ps일 때 첫 번째를 −11 ps로 고치면 두 번째가 새로 WNS를 결정합니다. 한 곳에서 1 ps를 만회했어도 WNS는 −12 ps에서 −11.8 ps로 0.2 ps만 좋아집니다. 따라서 WNS 항에서는 0.2 / 10 / 3 ≈ **0.00667점**을 되찾습니다. TNS는 1 ps만큼 좋아지지만, 그만큼 감점도 줄어드는지는 아래에서 볼 TNS 허용치에 달려 있습니다.

Setup WNS는 **원본에서 부족했던 시간**을 기준으로 삼습니다. 원본이 −200 ps라면 1 ps를 만회해도 원래 부족분의 1 / 200만 줄어듭니다. Scene 가중치 1/3을 곱하면 약 **0.00167점**입니다. 이처럼 항목마다 기준이 달라서, [채점 코드][scorer]와 [설정 파일][config]을 읽을 때는 먼저 무엇과 비교하는지 확인하면 좋습니다.

| 항목 | 비교 기준 |
|---|---|
| Setup, dynamic power, leakage, 전기적 제약 위반 | 최적화 전 원본 `baseline.csv` |
| Hold와 overflow | 정해진 허용치 또는 임계값 |
| 평균 이동 거리 | 주최 측의 최적화 결과 `resizer.csv` |
| 도구 시간과 전체 실행 시간 | `runtimes.json`에 기록된 두 기준 시간 |

수식의 아래첨자 B, X, R은 어느 보고서에서 값을 읽는지 나타냅니다. B는 원본(`baseline.csv`), X는 적법성 검사를 통과한 후보(`summary.csv`), R은 주최 측의 Resizer 참조 설계(`resizer.csv`)입니다. 아래 [가중치][config]는 **2026년 12월 14일 기준 잠정값**입니다.

각 functional scene의 setup과 전력 점수에 가중치를 곱해 더한 값이 P<sub>PPA</sub>입니다. 여기서 hold 감점 H, 전기적 제약 위반에 따른 E, cell의 평균 이동 거리에 따른 D, 배선 수요가 용량을 초과한 양(overflow)에 따른 O를 빼면 **실행 시간을 제외한 점수 Q₀**가 됩니다. 실행 시간 항까지 빼면 총점 Q입니다. 두 점수 모두 높을수록 좋습니다.

$$
\begin{aligned}
Q_0 &= P_{\rm PPA}-H-E-D-O,\\
Q &= Q_0-R_{\rm time}.
\end{aligned}
$$

식을 읽을 때는 빼는 항의 부호에 주의해야 합니다. H와 O는 0 이상이지만 E와 D, 실행 시간 항은 비교 기준보다 나아지면 음수가 됩니다. 이때는 음수를 빼므로 점수가 올라갑니다.

### Setup과 전력

같은 scene에서 변경 전후의 setup WNS를 비교해 봅시다. 음수 부호를 그대로 두고 시간을 ns로 맞춥니다. 1 ns(나노초)는 1,000 ps이므로 −50 ps는 −0.05 ns입니다. 위반이 없으면 0을 씁니다. 이번에는 두 설계에서 똑같이 50 ps를 만회해 봅시다.

- −0.20 ns에서 −0.15 ns로 개선한 경우, 부족했던 200 ps 중 50 ps를 만회했습니다. Scene 가중치를 곱하기 전에 약 0.25점을 얻습니다.
- −1.00 ns에서 −0.95 ns로 개선할 때는 1,000 ps 중 50 ps를 만회했으므로 약 0.05점을 얻습니다.

Setup TNS도 같은 방식으로 개선율을 구합니다. WNS와 TNS의 개선율을 더한 뒤 functional scene마다 가중치 1/3을 곱합니다. 특히 조심할 곳은 원본에서 setup 위반이 없었던 scene입니다. 원래 부족분이 0이면 분모에 보정값 0.000001 ns만 남습니다. 작은 위반이 하나만 생겨도 WNS와 TNS 양쪽에서 큰 점수를 잃을 수 있습니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/normalization.svg" alt="같은 50 ps를 회복해도 원래 부족한 시간이 200 ps이면 4분의 1, 1,000 ps이면 20분의 1에 해당한다." width="540" height="345">
<figcaption>그림 23. 초록색 구간의 길이는 같습니다. 분모가 되는 원래 위반 폭이 달라서 가중치를 곱하기 전의 개선율은 위쪽이 아래쪽의 약 다섯 배입니다.</figcaption>
</figure>

[평가기][power-metrics]는 칩 전체의 **switching power와 cell 내부 전력을 더한 값**을 `dynamic_power_w`에 기록합니다. 따라서 [4절](#ppa)에서 두 net의 switching power가 12% 늘었다고 해서 이 칸에 12%를 적용할 수는 없습니다.

Dynamic power와 leakage power는 각각 원본 대비 감소율을 구한 뒤 0.05를 곱합니다. 세 functional scene의 가중치 합이 1이므로 어느 한 종류의 전력을 세 곳에서 모두 10% 줄이면 0.05 × 0.10 = 0.005점을 얻습니다. 반대로 전력이 늘면 감소율이 음수가 되어 점수를 잃습니다.

<details class="ispd-proof" markdown="1">
<summary>Setup과 전력 점수를 합산하는 식</summary>

x는 ns로 나타낸 setup WNS 또는 TNS입니다. 개선량 g를 계산할 때는 후보의 값 x<sub>X</sub>에서 원본의 값 x<sub>B</sub>를 뺍니다. 분모에 더하는 작은 상수 ε<sub>t</sub>(epsilon)는 절댓값 기호 **안쪽**에 들어갑니다. 반올림은 계산을 모두 마친 뒤에 합니다. 예를 들어 가중치가 1/3인 functional scene에서 setup WNS가 0에서 −1 ps로 바뀌면 WNS 한 항에서만 0.001 / 0.000001 / 3 ≈ **333.33점**을 잃습니다. 같은 위반이 TNS에도 들어갑니다.

$$
\begin{aligned}
g(x)&=\frac{x_X-x_B}{|x_B+\epsilon_t|},\\
\epsilon_t&=10^{-6}\ {\rm ns}.
\end{aligned}
$$

p는 dynamic power 또는 leakage power이고, p★는 원본 대비 감소율입니다. Functional scene c에서 가중치를 곱하기 전의 setup 점수가 G<sub>c</sub>, 전력 점수가 P<sub>c</sub>입니다. F는 functional scene의 집합입니다. 각 scene의 두 점수를 더한 뒤 가중치 w<sub>c</sub> = 1/3을 곱해 합산합니다.

$$
\begin{aligned}
p^\star&=\frac{p_B-p_X}{p_B},\\
G_c&=g(\mathrm{WNS}_c)+g(\mathrm{TNS}_c).
\end{aligned}
$$

$$
\begin{aligned}
P_{\rm PPA}&=\sum_{c\in F}w_c(G_c+P_c),\\
P_c&=0.05(p^\star_{\rm dyn,c}+p^\star_{\rm leak,c}).
\end{aligned}
$$

</details>

이 대회에서는 주어진 clock 주기에서 setup WNS와 TNS를 얼마나 개선했는지로 성능을 평가합니다. [그림 17](#ispd-ppa-tradeoff)에서 작은 buffer를 drive strength가 더 큰 것으로 바꾸면 F/D의 setup slack이 +10 ps에서 +22 ps로 늘어납니다. 두 값 모두 0 이상이므로 다른 endpoint에 변화가 없다면 여유가 12 ps 늘어도 **setup 점수 차이는 0점**입니다.

평가기는 면적을 `summary.csv`에 기록하지만 현행 채점식에는 면적 자체에 대한 가중치가 없습니다. 다만 더 큰 cell을 놓으려고 이웃 cell을 옮기거나 배선 용량을 초과하면 D나 O에서 점수를 잃을 수 있습니다.

### Hold는 두 허용치를 따로 적용한다

한 scene의 hold 감점은 두 항의 합입니다. 가장 큰 위반 폭(WNS의 절댓값)에서는 **10 ps**를, 모든 위반 폭의 합(TNS의 절댓값)에서는 **1 ns = 1,000 ps**를 넘는 부분만 따로 계산합니다. 한쪽이 허용치 안에 있어도 다른 쪽에서 감점을 받을 수 있습니다.
{: #hold-limits }

[그림 17](#ispd-ppa-tradeoff)에서는 drive strength가 큰 buffer를 썼을 때, [그림 19A](#corner-arrivals)에서는 작은 buffer로 BC에서 동작할 때 F/D의 hold가 2 ps 부족했습니다. 두 경우 모두 해당 scene에서 F/D만 위반했다면 최댓값과 합계가 똑같이 2 ps입니다. 두 허용치 안에 들어오므로 **hold 감점은 0점**입니다.

[3절 실습](#timing)의 초기값 −10 ps가 해당 scene에서 가장 나쁜 slack이라면 WNS는 허용치와 정확히 같아서 감점이 없습니다. TNS 감점 여부는 다른 endpoint 중 몇 곳에서 얼마나 위반했는지에 달려 있습니다.

다른 위반은 없고, 50개 endpoint에서 각각 12 ps씩 hold가 부족하다고 합시다. 이 scene의 hold WNS는 −12 ps, TNS는 50 × (−12 ps) = −600 ps입니다. Scene이 세 개인 설계에서 두 항의 감점을 따로 계산해 봅시다.

- **WNS**를 보면 가장 큰 위반 폭은 0.012 ns입니다. 허용치 0.010 ns를 빼면 0.002 ns가 남습니다. 이 초과분을 허용치에 0.000001 ns를 더한 값으로 나누면 0.002 / 0.010001 ≈ 0.200점입니다. Scene 가중치 1/3을 곱하면 약 0.06666점을 잃습니다.
- **TNS**는 위반 폭을 모두 합쳐도 0.60 ns입니다. 허용치 1 ns를 넘지 않아 감점은 0점입니다.

이때 한 곳만 고치면 나머지 49곳이 여전히 −12 ps이므로 WNS 감점은 그대로입니다. **50곳이 모두** −9 ps까지 좋아지면 WNS 감점이 사라집니다. −2 ps까지 더 개선해도 WNS 점수는 그대로입니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cost.svg" alt="Hold WNS의 크기가 10 ps까지는 감점이 0이고 이후에는 직선으로 증가합니다. 12 ps에서 가중치를 곱하기 전 감점은 약 0.2점입니다." width="540" height="424">
<figcaption>그림 24. 같은 endpoint가 계속 최악이라고 해 봅시다. Scene이 세 개라면 위반 폭이 10&nbsp;ps를 넘는 구간에서 1&nbsp;ps를 줄일 때마다 약 0.03333점을 얻습니다. 허용치 안에서는 기울기가 0입니다.</figcaption>
</figure>

반대로 **TNS에서만 감점을 받는 경우**도 있습니다. 200개 endpoint의 hold slack이 모두 −6 ps라면 WNS는 허용치 안에 있지만 TNS는 200 × (−6 ps) = −1.2 ns입니다. TNS만 허용치를 0.2 ns 넘으므로 가중치 1/3을 적용하면 약 0.2 / 3 = **0.06667점**을 잃습니다.

<figure class="ispd-plot" id="hold-distribution">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/hold-distribution.svg" alt="위반 폭이 12 ps인 곳 50개는 최대 12 ps, 합계 600 ps다. 6 ps인 곳 200개는 최대 6 ps, 합계 1,200 ps다. 위쪽은 WNS, 아래쪽은 TNS만 허용치를 넘는다." width="540" height="530">
<figcaption>그림 24A. 세로 막대 하나는 위반 폭이 같은 endpoint 10개를 묶은 것입니다. 가장 높은 막대의 높이는 WNS의 절댓값이고 가로 막대의 길이는 TNS의 절댓값입니다. 빨간 부분은 위쪽에서는 10&nbsp;ps, 아래쪽에서는 1,000&nbsp;ps를 초과한 양입니다.</figcaption>
</figure>

두 예에서 잃는 점수는 거의 같지만, 감점을 없애는 방법은 다릅니다. 위쪽은 50곳 **모두**에서 위반 폭을 적어도 2 ps씩 줄여야 합니다. 아래쪽은 **합계**를 200 ps 줄이면 됩니다. 200곳에서 1 ps씩 줄여도, 40곳에서 5 ps씩 줄여도 됩니다. 어느 경우든 다른 곳의 slack은 나빠지지 않는다고 가정했습니다.

이번에는 위쪽 예에서 총 **100 ps**만 줄일 수 있다고 합시다. 10곳에서 10 ps씩 줄이는 방법과 50곳에서 2 ps씩 줄이는 방법을 비교해 보세요. TNS는 둘 다 −500 ps입니다. 첫 번째 방법에서만 감점이 남는 이유는 어느 endpoint를 보면 알 수 있을까요?

{% include interactive/article-lab.html id="ispd-hold-budget" %}

Slack이 음수인 한 timing 위반은 남아 있습니다. 대회에서 감점이 사라졌더라도 실제 칩의 최종 검증(signoff)에서는 여전히 해결해야 할 문제입니다.

<details class="ispd-proof" markdown="1">
<summary>모든 scene의 hold 감점을 합산하는 식</summary>

x에는 ns로 표시한 hold WNS 또는 TNS를 부호까지 그대로 넣습니다. 위반 폭 −x에서 허용치 τ를 뺀 뒤 양수만 남기는 연산을 [z]₊ = max(0, z)로 씁니다. 분모에는 ε<sub>t</sub> = 0.000001 ns를 더합니다. H<sub>c</sub>는 scene c에서 두 감점을 합한 값입니다. Scene 가중치 v<sub>c</sub>는 scene이 세 개면 1/3, 여섯 개면 1/6입니다.

$$
h(x,\tau)=\frac{[-x-\tau]_+}{\tau+\epsilon_t}.
$$

$$
\begin{aligned}
H &= \sum_c v_c H_c,\\
H_c &= h(\mathrm{WNS}^{h}_c,0.01)\\
    &\quad +h(\mathrm{TNS}^{h}_c,1).
\end{aligned}
$$

</details>

<details class="ispd-proof" markdown="1">
<summary>ERC, displacement, overflow와 실행 시간까지 계산하기</summary>

각 scene에서 전기적 제약 j의 한도를 넘은 pin마다 초과량을 구하고 모두 더하면 e가 됩니다. 위반한 pin 수가 같아도 초과량의 합은 크게 다를 수 있습니다. 최대 slew, 최대 capacitance, 최대 fanout 순으로 단위는 ps, fF, 개수이고 분모에 더하는 epsilon은 각각 0.001, 0.000001, 0.000001입니다. Scene 가중치는 setup과 같습니다.

$$
E=0.1\sum_c w_c\sum_{j}
 \frac{e_{X,c,j}-e_{B,c,j}}{e_{B,c,j}+\epsilon_j}.
$$

한 functional scene에서 slew 초과량의 합이 0에서 1 ps로 늘면 0.1 × 1 / 0.001 / 3 ≈ 33.33점을 잃습니다. Timing을 개선해 얻은 점수를 ERC 하나로 모두 잃을 수 있습니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/slew-excess.svg" alt="Slew 한도를 50 ps로 두면 A, B, C가 한도를 넘는 양은 각각 0.6 ps, 0 ps, 0.4 ps로 합계는 1 ps다." width="540" height="405">
<figcaption>그림 25. 세 pin의 slew 한도를 50&nbsp;ps로 가정했습니다. B에 0.5&nbsp;ps의 여유가 있어도 A와 C의 초과량을 상쇄하지는 않습니다. 빨간 구간만 더하면 1&nbsp;ps입니다.</figcaption>
</figure>

Displacement는 원본의 이동 가능한 cell 중 변경 후에도 남아 있는 cell을 대상으로 계산합니다. Cell마다 가로 이동 거리와 세로 이동 거리를 더한 값(Manhattan distance)의 평균을 구합니다. 단위는 µm입니다. 새로 넣은 buffer는 원래 좌표가 없어 제외합니다.

D를 계산하는 식에서 d 위의 가로줄은 평균을 뜻합니다. 배선 수요가 용량을 초과한 양을 o라고 합시다. 한 곳에서 발생한 최대 overflow와 설계 전체의 overflow 합계에 각각 감점을 매긴 뒤 더한 값이 O입니다. 두 항의 임계값 θ는 현재 모두 0입니다. [z]₊ = max(0, z)이므로 임계값을 넘는 부분만 반영하고, 분모의 최솟값은 1입니다.

$$
\begin{aligned}
D&=0.05\frac{\bar d_X-\bar d_R}{\bar d_R+10^{-6}},\\
O&=\sum_{j\in\{\max,\rm total\}}
\frac{[o_j-\theta_j]_+}{\max(1,\theta_j+10^{-6})}.
\end{aligned}
$$

D와 O는 설계마다 한 번씩만 적용합니다. 설계 전체에서 한 곳만 배선 용량을 1단위 초과해도 최댓값과 합계가 모두 1이므로 2점을 잃습니다. 반대로 평균 이동 거리가 참조값보다 작으면 D가 음수가 됩니다. 점수에서 음수를 빼므로 이때는 점수가 올라갑니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/physical-cost.svg" alt="위쪽은 cell을 수평으로 2 µm 옮긴 예이고, 아래쪽은 배선 세 개가 지날 수 있는 곳에 배선 네 개가 몰린 예다." width="540" height="367">
<figcaption>그림 26. 위쪽 cell의 이동 거리는 2&nbsp;µm입니다. 아래쪽 빨간 선이 설계 전체에서 유일하게 용량을 초과한 배선이라면 최대 overflow와 전체 overflow가 모두 1입니다.</figcaption>
</figure>

Tool time t는 참가자 프로그램을 실행한 시간입니다. Flow time f는 여기에 검증과 평가 시간을 더한 전체 경과 시간입니다. 두 시간을 각각 주최 측이 공개한 해당 항목의 기준 시간과 비교합니다.

$$
\begin{aligned}
R_{\rm time}&=0.05\left(\frac{t_X}{t_R}-1\right)\\
&\quad+0.05\left(\frac{f_X}{f_R}-1\right).
\end{aligned}
$$

도구 실행 시간은 같은데 평가기의 배선 작업만 느려졌다면 flow 항에서만 손해를 봅니다. 주최 측은 최종 평가 장비에서 기준 시간을 다시 측정할 예정입니다.

</details>

### 경로가 빨라졌는데도 점수가 떨어지는 이유
{: id="경로를-단축하고도-점수가-떨어지는-경우" }

AES에서 적법성 검사를 통과한 두 후보를 비교해 봅시다. 경로 하나를 더 빠르게 만든 후보가 다른 후보보다 setup에서 0.024점을 더 얻지만, 전력에서 0.003점을 잃고 ERC 감점도 0.002점 더 받는다고 합시다. Hold를 비롯한 나머지 항이 같다면 이 후보가 실행 시간을 제외하고 **ΔQ₀ = 0.024 − 0.003 − 0.002 = +0.019점** 앞섭니다.

이번에는 이 후보에서 참가자 프로그램만 10초 더 걸리고 검증과 평가에 걸리는 시간은 같다고 합시다. 프로그램 실행 시간(tool time)을 포함하는 전체 시간(flow time)도 10초 늘어납니다. 두 항의 계수는 각각 0.05입니다. [AES 기준 시간][times]을 대입하면 0.05 × (10 / 83.357 + 10 / 255.5233) ≈ 0.00796점을 잃습니다. 그래도 총점은 **약 0.0110점** 앞섭니다.

그런데 경로가 빨라지면서 한 corner에서 hold WNS까지 −9 ps에서 −11 ps로 나빠지면 결과가 뒤집힙니다. TNS는 그대로 허용치 안에 있다고 합시다. 늘어난 2 ps 중 10 ps 허용치를 넘는 부분은 1 ps입니다. 단위를 ns로 맞추면 WNS 감점만 0.001 / 0.010001 / 3 ≈ 0.03333점 늘어납니다. 실행 시간을 제외해도 ΔQ₀ = 0.019 − 0.03333 ≈ −0.01433점으로 이미 뒤처집니다. 시간 비용까지 빼면 총점 차이는 **−0.0223점**입니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/score-swing.svg" alt="예시 점수 차이가 +0.0190점에서 시간 비용을 반영하면 +0.0110점, hold까지 반영하면 −0.0223점으로 바뀐다." width="540" height="377">
<figcaption>그림 27. 처음 두 막대는 hold 감점이 같을 때의 점수 차이입니다. 두 번째 막대부터 추가 실행 시간을 반영했습니다. 마지막 막대에서는 hold WNS가 −9&nbsp;ps에서 −11&nbsp;ps로 나빠져 허용치를 1&nbsp;ps 넘습니다. 이때 경로가 더 빠른 후보의 총점이 오히려 낮아집니다.</figcaption>
</figure>

## 7. 공개 AES 설계로 점수 계산하기
{: #public-data }

[6절의 예](#score)에서는 한 곳에서 hold 허용치를 1 ps 넘긴 탓에 순위가 바뀌었습니다. 반면 **공개 AES 참조 설계는 BC에서 일곱 곳이 hold를 위반해도 감점이 0점**입니다. 가장 큰 위반 폭은 0.7747 ps로 10 ps보다 작고, 일곱 곳을 모두 더해도 2.786 ps로 1,000 ps에 한참 못 미칩니다. [6절의 두 허용치](#hold-limits)를 모두 지킨 셈입니다.

[원본 `baseline.csv`][aesb]와 [주최 측 Resizer 결과 `resizer.csv`][aesr]의 **BC 행**을 나란히 놓으면 차이가 보입니다. 아래 표의 첫 세 행은 보고서에서 가져왔습니다. WNS는 ps로 환산하고 WNS와 TNS 모두 반올림했습니다. 마지막 두 행은 반올림 전의 값으로 계산한 감점에 BC 가중치 1/3을 곱한 결과입니다.

| BC hold | 원본 | 참조 |
|---|---:|---:|
| 위반 지점 수 | 195 | 7 |
| WNS (ps) | −18.5681 | −0.7747 |
| TNS (ns) | −1.379746 | −0.002786 |
| WNS 감점 | 0.285576 | 0 |
| TNS 감점 | 0.126582 | 0 |
{: .ispd-hold }

원본은 두 허용치를 모두 넘어 **BC에서만 0.412158점**을 잃습니다. 가장 나쁜 한 곳의 위반 폭으로 WNS 감점 0.285576점이 정해집니다. TNS를 계산할 때는 그곳을 포함해 195곳의 위반 폭을 모두 더합니다. 여기서 0.126582점을 더 잃습니다.

<details class="ispd-proof" markdown="1">
<summary>단위를 맞추고 BC 가중치를 적용해 0.412158점 구하기</summary>

1. WNS의 단위를 ns로 맞춥니다. 1 ns = 1,000 ps이므로 −18.56813 ps는 −0.01856813 ns입니다. TNS는 이미 ns 단위입니다.
2. 위반 폭에서 각 허용치를 뺍니다. WNS는 0.00856813 ns, TNS는 0.37974643 ns만큼 허용치를 넘었습니다.
3. WNS 초과분은 0.010001 ns로, TNS 초과분은 1.000001 ns로 나눕니다. 각 허용치에 0.000001 ns를 더한 값입니다. BC는 세 scene 중 하나이므로 두 항에 각각 가중치 1/3을 곱합니다. 두 값을 더하면 전체 hold 감점 H 중 BC에서 잃은 점수가 나옵니다.

$$
\begin{aligned}
v_{\rm BC}H_{\rm BC}
&=\frac{1}{3}\frac{0.01856813-0.010}{0.010001}\\
&\quad+\frac{1}{3}\frac{1.37974643-1}{1.000001}\\
&\simeq 0.412158.
\end{aligned}
$$

</details>

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/aes-hold.svg" alt="공개 AES의 BC에서 원본은 hold 허용치 두 개를 모두 넘지만 참조 설계는 WNS 허용치의 7.75%, TNS 허용치의 0.28%에 그친다." width="540" height="369">
<figcaption>그림 28. 점선은 WNS에서는 10&nbsp;ps, TNS에서는 1&nbsp;ns입니다. 참조 설계 R에 hold 위반이 7곳 남아 있어도 두 막대 모두 점선 안에 들어오므로 감점은 0입니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Python으로 AES의 hold 감점 검산하기</summary>

Python 3.6 이상에서 그대로 실행할 수 있습니다. WNS와 TNS 옆에 허용치를 넘은 시간과 scene 가중치를 곱한 감점이 차례로 나옵니다. 참조 설계도 확인하려면 위 표의 값을 ns로 맞춰 두 함수 호출의 첫 번째 인수에 각각 `-0.0007747`과 `-0.002786`을 넣어 보세요. 두 감점 모두 0점이 됩니다.

```python
# One BC scene out of three. Times in ns.
weight = 1 / 3

def hold(slack, limit):
    excess = max(0.0, -slack - limit)
    cost = weight * excess / (limit + 1e-6)
    return excess, cost

w, wc = hold(-0.01856813, 0.010)
t, tc = hold(-1.37974643, 1.000)
print(f"WNS  {w:.8f} ns  {wc:.6f} pt")
print(f"TNS  {t:.8f} ns  {tc:.6f} pt")
print(f"BC total         {wc + tc:.6f} pt")
```

원본 설계의 실행 결과

```text
WNS  0.00856813 ns  0.285576 pt
TNS  0.37974643 ns  0.126582 pt
BC total         0.412158 pt
```

</details>

**TC와 WC에서는 원본도 참조 설계도 hold 감점이 없습니다.** [원본][aesb]과 [참조 설계][aesr]의 나머지 두 행에서 위반 폭을 ps로 환산해 비교하면 이유가 보입니다.

- **TC**에서는 위반 지점이 109곳에서 95곳으로 줄었습니다. 가장 큰 위반 폭은 7.7336 ps에서 5.0452 ps로, 합계는 226.772 ps에서 200.604 ps로 줄었습니다.
- **WC**에서는 47곳에서 44곳으로 줄었습니다. 가장 큰 위반 폭은 3.8552 ps에서 3.8536 ps로, 합계는 68.113 ps에서 65.934 ps로 줄었습니다.

두 corner 모두 처음부터 최댓값은 10 ps, 합계는 1,000 ps 이내였습니다. 따라서 원본의 hold 감점은 BC에서 계산한 **H(B) = 0.412158점**이 전부이고, 참조 설계는 **H(R) = 0점**입니다. 같은 pin이 여러 corner에서 위반할 수 있으므로 참조 설계의 7 + 95 + 44를 서로 다른 pin의 수로 해석하면 안 됩니다.

이제 같은 두 파일에서 참조 설계가 setup으로 얼마나 벌고 전력으로 얼마나 잃었는지 계산해 봅시다. **WC 행의 setup WNS**는 −0.444280 ns에서 −0.261485 ns로 좋아졌습니다. 원래 부족했던 0.444280 ns 중 0.182795 ns를 만회했으므로 0.182795 / 0.444280 × 1/3 ≈ 0.13715점입니다. TNS는 −65.486745 ns에서 −42.256623 ns로 좋아져 0.11824점을 더 얻습니다. WC에서 얻은 setup 점수는 약 0.25539점이고, BC와 TC까지 합치면 0.61574점입니다.

전력은 **BC 행**을 예로 보겠습니다. Dynamic power는 0.250 W에서 0.307 W로 약 23%, leakage power는 24.3 µW에서 46.9 µW로 약 93% 늘었습니다. 반올림 전의 증가율에 전력 계수 0.05와 BC 가중치 1/3을 곱하면 각각 약 0.00380점과 0.01550점을 잃습니다. W로 환산하면 leakage power의 증가량이 훨씬 작습니다. 그런데도 점수를 더 많이 잃는 이유는 원본에 비해 거의 두 배로 늘었기 때문입니다.

세 corner를 합치면 setup에서 0.6157점을 얻고 전력에서 0.0577점을 잃습니다. 따라서 AES 참조 설계의 **P<sub>PPA</sub>는 0.6157 − 0.0577 ≈ +0.5580점**입니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/aes.svg" alt="AES 참조 설계는 setup에서 약 0.6157점, 전기적 위반 감소로 0.0333점을 얻고 전력에서 0.0577점을 잃습니다." width="540" height="432">
<figcaption>그림 29. 공개 참조 설계를 후보 X로 넣으면 Q₀는 0.591343점입니다. Hold 위반 폭은 허용치 이내이고 overflow는 0이며, 이동 거리는 비교 기준과 같습니다. ERC 감점이 음수여서 이 항에서는 점수를 얻습니다.</figcaption>
</figure>

그림 29에서 P<sub>PPA</sub>에 더해진 0.0333점은 WC에서 나옵니다. 원래 slew 한도를 넘었던 pin 79개가 모두 한도를 지키면서 초과량의 합이 약 1,565.054 ps에서 0으로 줄었습니다. 초과량을 100% 줄였으므로 ERC 계수 0.1과 WC 가중치 1/3을 적용하면 −E ≈ +0.0333점입니다. 따라서 **참조 설계의 시간 제외 점수 Q₀(R)**는 0.5580 + 0.0333 ≈ **0.5913점**입니다.

Setup과 전력, ERC는 모두 원본에 비해 얼마나 달라졌는지로 점수를 계산합니다. 모든 항목을 이렇게 채점한다면 원본의 점수는 당연히 영입니다. 그렇다면 참조 설계의 점수만 봐도 원본보다 얼마나 나아졌는지 알 수 있겠지요.

그렇다면 원본에서 참조 설계로 바꿔 얻은 점수도 0.5913점일까요? **실제 차이는 0.953508점**입니다. 원본의 점수가 0점이 아니기 때문입니다. 원본은 자기 자신과 비교하므로 setup, 전력, ERC의 변화가 모두 0이고 overflow도 없습니다. 하지만 hold에서 0.412158점을 잃습니다. 반면 cell의 평균 이동 거리는 참조 설계와 비교합니다. 원본은 cell을 하나도 옮기지 않아 D가 음수이고, 이를 빼면 약 0.049993점을 얻습니다.

<details class="ispd-proof" markdown="1">
<summary>CSV의 원래 값으로 0.591343점과 0.049993점 검산하기</summary>

[채점식][scorer]에 두 CSV의 값을 넣고 scene 가중치까지 곱한 결과입니다. 각 열은 총점에 더할 값입니다. 마지막 열은 감점 E를 빼는 항입니다. WC에서는 E가 음수이므로 점수를 얻습니다.

| Corner | Setup | 전력 | −E |
|---|---:|---:|---:|
| BC | +0.149153 | −0.019301 | 0 |
| TC | +0.211192 | −0.019088 | 0 |
| WC | +0.255391 | −0.019337 | +0.033333 |
| 합계 | +0.615736 | −0.057726 | +0.033333 |
{: .ispd-contributions }

세 열의 합은 0.615736 − 0.057726 + 0.033333 ≈ **0.591343점**입니다. 참조 설계에서는 H, D, O가 모두 0입니다.

원본의 평균 이동 거리는 0 µm, 참조 설계의 `average_displacement_um`은 약 0.00724798 µm입니다. 따라서 원본의 이동 거리 항은 −D(B) = 0.05 × 0.00724798 / (0.00724798 + 0.000001) ≈ **0.049993점**입니다.

</details>

- 원본 점수 Q₀(B) ≈ 0.049993 − 0.412158 = **−0.362165점**
- 원본에서 참조 설계로 바꿨을 때의 이득 Q₀(R) − Q₀(B) ≈ 0.591343 − (−0.362165) = **0.953508점**

원본 점수를 빼는 순간 hold에서 되찾은 0.412158점이 반영됩니다. 이 값을 참조 설계 점수에도 더하면 같은 개선을 두 번 세게 됩니다.

<details class="ispd-proof" markdown="1">
<summary>두 설계의 점수 차이를 항목별로 다시 더해 보면?</summary>

원본에서 참조 설계로 바꿀 때 얻는 점수와 잃는 점수를 분리할 수 있습니다.

- Setup과 전력, ERC를 합쳐 **+0.591343점**을 얻습니다.
- 원본에서 잃었던 hold 감점이 사라져 **+0.412158점**을 되찾습니다.
- 원본이 cell 이동 거리에서 앞섰던 **0.049993점**을 잃습니다.

합계는 0.591343 + 0.412158 − 0.049993 = **0.953508점**입니다. 원본과의 차이를 구할 때는 hold에서 되찾은 점수와 이동 거리에서 잃은 점수를 함께 반영해야 합니다.

</details>

**후보 X의 점수가 음수여도 원본보다 나아졌을까요?** 원본이 −0.362165점이므로 가능합니다. 예를 들어 X가 −0.262165점이라면 원본보다 **0.10점 높습니다**. 이 차이를 참조 설계까지의 격차인 0.953508점으로 나누면 약 **10.5%**입니다.

<figure class="ispd-plot" id="reference-gap">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/reference-gap.svg" alt="시간을 제외한 점수를 수직선에 놓으면 원본은 −0.362165, 가상의 후보는 −0.262165, 참조 설계는 +0.591343이다. 후보는 음수지만 원본보다 오른쪽에 있다." width="540" height="404">
<figcaption>그림 29A. 원본 B에서 참조 설계 R까지의 거리 중 초록색 부분이 후보 X가 줄인 격차입니다. X가 R과 같아지면 100%이고, R보다 오른쪽에 있으면 100%를 넘습니다.</figcaption>
</figure>

### 설계에 따라 달라지는 병목
{: id="여섯-설계의-병목이-서로-다르다" }

AES 원본에서는 WNS 항이 hold 감점의 **0.285576 / 0.412158 ≈ 69.3%**를 차지합니다. 가장 나쁜 한 곳을 고치면 그다음으로 나쁜 곳이 WNS를 결정할 수 있어, 한 번에 이 점수를 모두 되찾는다는 보장은 없습니다. 다른 설계에서도 가장 나쁜 경로부터 고치는 게 유리할까요? JPEG에서는 여러 곳의 위반 폭을 더한 TNS가 더 중요하고, 두 scan 설계에서는 먼저 test mode를 살펴봐야 합니다.

아래 표는 [주최 측 공개 결과][references]를 설계별로 비교한 것입니다. H(B)와 H(R)은 각각 원본과 참조 설계가 hold에서 **잃는 점수**입니다. G(R)은 참조 설계가 setup에서 **얻는 점수**로, 각 scene의 가중치를 이미 반영했습니다.
{: #design-costs }

Q₀(R)은 참조 설계의 점수에서 실행 시간 항만 뺀 값입니다. 전력 등 다른 항목은 모두 포함합니다. 표를 계산할 때만 도구 시간과 전체 실행 시간에 각각의 기준값을 넣어 시간 항을 0으로 만들었습니다. 마지막 열은 도구 시간이 1초 늘고 그만큼 전체 실행 시간도 1초 늘 때 잃는 점수입니다.

| Case | H(B) | H(R) | G(R) | Q₀(R) | Δcost / s |
|---|---:|---:|---:|---:|---:|
| AES | 0.4122 | 0 | 0.6157 | 0.5913 | 0.0007955 |
| AES scan | 5.2810 | 0.8584 | 0.6223 | −0.2581 | 0.0004834 |
| JPEG | 1.3946 | 0 | 0.7542 | 0.7735 | 0.0004648 |
| JPEG scan | 12.9677 | 0.1754 | 0.7520 | 0.6952 | 0.0001918 |
| Nyuzi | 247.7076 | 6.8010 | 0.5965 | −6.0508 | 0.0000256 |
| Coral NPU | 373.5708 | 1.8767 | 0.6194 | −1.2489 | 0.0000035 |
{: .ispd-rows }

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/six-cases.svg" alt="원래 hold 감점 중 참조 설계에 남은 비율은 기능 모드 전용 AES와 JPEG에서 0%, AES scan에서 16.25%다." width="540" height="439">
<figcaption>그림 30. 각 설계에서 참조 결과의 hold 감점을 원본의 hold 감점으로 나눴습니다. Coral NPU는 원본 감점의 약 0.5%만 남았는데도 그 값이 약 1.88점에 이릅니다.</figcaption>
</figure>

다른 값이 그대로라면 AES 원본에서 hold 감점을 없애 0.4122점을 되찾을 수 있습니다. AES scan에서는 참조 설계도 hold로 0.8584점을 잃습니다. 이 차이를 보면 첫 실험에서 살펴볼 경로도 달라집니다.

1. **AES에서는 가장 나쁜 두 곳의 slack 차이를, JPEG에서는 전체 위반 폭을 봅니다.** AES에서 두 값의 차이가 작다면 한 곳만 고쳐서 얻을 수 있는 WNS 점수도 작습니다. JPEG는 BC에서 가장 큰 위반 폭이 약 10.215 ps로 허용치에 가깝지만 합계는 약 5.162 ns입니다. 가장 나쁜 한 곳만 고쳐서는 TNS 감점이 대부분 남습니다.
2. **Scan 설계에서는 어떤 mode에서 왜 감점됐는지 확인합니다.** AES와 JPEG의 scan 설계에서는 원본 hold 감점 전부가 test scene 세 곳에서 생깁니다. JPEG scan은 BC test에서만 약 8.797점을 잃습니다. Functional mode에서 setup을 개선해도 scan 경로의 hold 문제는 그대로 남을 수 있습니다.
3. **Coral NPU에서는 먼저 위반 규모를 파악합니다.** BC의 hold TNS는 약 −814 ns이고 허용치는 1 ns입니다. 그래서 수백 점을 되찾아도 Q₀가 음수일 수 있습니다. 한두 경로만 살펴서는 전체 위반 폭을 얼마나 줄일 수 있을지 판단하기 어렵습니다. 많은 경로를 조사할 때는 필요한 메모리를 먼저 추정하고, endpoint를 차례로 읽으면서 유망한 후보만 남기는 방법을 시험해 볼 만합니다.

## 8. 평가 환경을 준비하고 직접 실행하기
{: #run }

[7절](#public-data)에서 AES 원본의 BC hold 위반이 195곳이라는 사실을 확인했습니다. 공개된 요약표만으로도 감점은 계산할 수 있습니다. 어느 gate를 지나온 신호가 얼마나 일찍 도착했는지까지 알려면 경로 보고서가 필요합니다. 어디까지 직접 해 볼지에 따라 준비물이 달라집니다.

- **Python만 있으면** 예제 네 가지로 계산을 따라 할 수 있습니다.
- **Git으로 공개 자료까지 받으면** 아래 ‘여섯 행 검산하기’에서 주최 측 CSV를 읽어 여섯 설계의 실행 시간을 제외한 점수 Q₀를 구할 수 있습니다.
- **Docker에서 AES 원본을 평가하면** 각 경로의 지연을 담은 보고서가 생깁니다. 실행 환경을 갖추지 않아도 [9절의 예시 보고서](#path-ledger)로 읽는 법을 익힐 수 있습니다.

<details class="ispd-proof" markdown="1">
<summary>어느 창에서 실행하고, 결과는 어디서 찾을까?</summary>

터미널은 명령을 입력하는 창이고, 셸은 그 명령을 읽고 실행하는 프로그램입니다. `pwd`는 현재 디렉터리의 경로를, `ls`는 그 안에 있는 파일과 디렉터리를 보여 줍니다. 명령에서 `$PWD`는 현재 디렉터리의 전체 경로로 바뀝니다.

1. 아래 ‘공개 저장소 내려받기’의 명령을 모두 실행한 뒤 `ispd27-work`에서 `ls`를 입력합니다. `ISPD27-Contest`, `solution`, `runs`가 보이면 준비가 끝났습니다.
2. 그 자리에서 아래의 `docker run`을 실행하면 **같은 터미널 창**에서 컨테이너 안의 셸이 시작됩니다. `pwd`는 `/work/ISPD27-Contest`를 출력하고, `ls /work`로 아까 본 세 디렉터리를 다시 볼 수 있습니다.
3. 예를 들어 평가기가 `/work/runs/session.abc123/input/summary.csv`를 쓰면, 내 컴퓨터에서는 `ispd27-work/runs/session.abc123/input/summary.csv`를 열면 됩니다. 한 파일을 두 경로로 본 것입니다. `exit`로 컨테이너를 나가면 파일은 남지만 그 셸에서 정한 변수는 사라집니다.

</details>

### Python만으로 예제 네 가지 실행하기
{: #examples }

[worked_examples.py]({{ site.baseurl }}/assets/code/ispd-2027/worked_examples.py)를 내려받고 저장한 디렉터리에서 터미널을 엽니다. Python 3.8 이상이면 별도 패키지 없이 실행할 수 있습니다.

```bash
python3 worked_examples.py
```

첫 예제의 `20 10 10 True`를 왼쪽부터 읽어 보세요. [3절](#timing)의 경로에 20 ps를 더하자 setup과 hold에 10 ps씩 여유가 생겼습니다. 마지막 `True`는 두 검사를 모두 통과했다는 뜻입니다.

두 번째 예제는 코드에 적어 둔 AES 원본의 공개 측정값으로 BC hold 감점 약 **0.412158점**을 계산합니다. 나머지 두 예제는 9절의 경로 지연 계산과 10절의 두 변경안 비교를 미리 해 보는 연습입니다. 네 예제 중 실제 AES 수치를 쓰는 것은 두 번째뿐입니다.

### 공개 저장소 내려받기

Git으로 공개 자료를 받습니다. `checkout` 뒤의 긴 문자열은 [7절에서 사용한 버전][snapshot]을 가리킵니다. `rev-parse`가 같은 문자열을 출력하는지 확인하세요. `git -C`는 해당 Git 명령에만 디렉터리를 지정하므로 셸은 계속 `ispd27-work`에 있습니다.

먼저 본인 컴퓨터(**호스트**)의 터미널에서 시작합니다. 직접 작성할 코드는 `solution`에, 실행 결과는 `runs`에 보관합니다. 뒤의 Docker 실습은 Linux x86-64 환경을 기준으로 합니다.

```bash
mkdir ispd27-work && cd ispd27-work
git clone https://github.com/ABKGroup/ISPD27-Contest.git
git -C ISPD27-Contest checkout --detach d8c5a39b0ca15f7b7cd516db3e1ab536946695d0
git -C ISPD27-Contest rev-parse HEAD
mkdir solution runs
```

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/local-flow.svg" alt="호스트 작업 폴더가 컨테이너의 /work에 연결됩니다. 검산용 Python 파일과 대회 저장소, solution과 runs 디렉터리가 같은 폴더에 있습니다." width="540" height="439">
<figcaption>그림 31. 호스트와 컨테이너에서 같은 파일을 봅니다. 원본을 평가할 때는 <code>solution/</code>을 비워 둡니다. 나중에 직접 만든 최적화 프로그램과 로컬 평가용 <code>run.sh</code>를 여기에 넣습니다. 공개 CSV를 Python으로 검산하는 단계는 건너뛰어도 됩니다. 평가 결과는 매번 <code>/work/runs</code> 아래 새 디렉터리에 저장합니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Docker를 실행하기 전에 Python으로 여섯 행 검산하기</summary>

호스트에 Python 3가 있으면 [inspect_reference.py]({{ site.baseurl }}/assets/code/ispd-2027/inspect_reference.py)를 내려받아 `ispd27-work` 안에 `ISPD27-Contest`와 나란히 둡니다. `ispd27-work`에서 괄호까지 포함해 다음 명령을 실행하세요. 괄호 안에서만 디렉터리가 바뀌므로 곧바로 이어서 Docker 명령을 실행할 수 있습니다.

```bash
(cd ISPD27-Contest && python3 -B ../inspect_reference.py --details)
```

AES 행에서 원본의 hold 감점 `input-H`가 0.4122인지 확인하세요. 앞서 계산한 0.412158점을 소수 넷째 자리까지 반올림한 값입니다. 참조 설계에서 실행 시간을 제외한 점수 `ref-Q0`는 7절의 0.5913과 일치해야 합니다. 상세 출력에는 원본 점수 Q₀(B)와 두 설계의 점수 차이 Q₀(R) − Q₀(B)도 나옵니다.

출력에서 `ERC`는 점수에서 뺄 감점 E입니다. AES의 `ERC`가 −0.0333으로 표시되면 [7절 표](#public-data)에서 총점에 더한 −E가 +0.0333이라는 뜻입니다.

이 스크립트는 방금 받은 저장소의 `evaluator/score.py`에서 `read_summary`와 `calculate`를 불러옵니다. 공개 파일은 그대로 두고 메모리에서 원본과 참조 설계의 점수를 같은 기준으로 계산합니다. 여기까지는 채점식을 검산한 셈입니다. 참가자 프로그램의 실제 점수를 구하려면 실행 시간까지 측정해야 합니다.

값이 다르면 Git 버전과 채점 가중치, scene 이름, 단위를 확인합니다. 특히 `aes`와 `aes/scan`은 참조 파일을 따로 씁니다.

</details>

### AES 원본 평가하기

Docker **이미지**에는 필요한 도구와 라이브러리가 들어 있습니다. 이 이미지로 만든 실행 환경이 **컨테이너**입니다. 호스트의 `ispd27-work` 디렉터리에서 아래 명령을 실행하면 마지막 줄에서 컨테이너 안의 셸이 열립니다.

`-v`는 호스트의 현재 디렉터리를 컨테이너 안의 `/work`에 연결하고, `-w`는 셸이 시작될 위치를 `/work/ISPD27-Contest`로 정합니다. 셸을 닫으면 `--rm` 옵션에 따라 컨테이너가 삭제됩니다. `/work`에 쓴 파일과 공개 저장소에 가한 수정은 호스트에 남습니다. 원본과 섞이지 않도록 새 결과는 `/work/runs`에 저장합니다.

```bash
docker pull udxs/ispd27:v2
docker image inspect udxs/ispd27:v2 --format '{% raw %}{{json .RepoDigests}}{% endraw %}'
docker run --rm -it -v "$PWD:/work" -w /work/ISPD27-Contest udxs/ispd27:v2
```

`docker image inspect`가 출력하는 이미지 식별자(digest)를 Git 버전과 함께 적어 둡니다. 나중에 `v2`가 다른 이미지를 가리킬 수 있습니다. 제출 전에는 [최신 저장소][contest]를 확인합니다. Apptainer를 쓴다면 [환경 안내][docker]에서 파일을 쓸 수 있도록 overlay를 설정하는 방법도 볼 수 있습니다.

**이제부터는 컨테이너 안의 셸을 씁니다.** 먼저 도구 네 개의 경로와 OpenROAD 버전이 출력되는지 확인합니다. `df -h`는 남은 용량을, `df -i`는 남은 inode 수를 보여 줍니다. 파일마다 inode가 필요하므로 용량이 남아도 inode가 바닥나면 파일을 더 만들 수 없습니다. [시작 스크립트][entry]가 `OPENROAD_EXE`에 지정한 파일이 없다면 아래 `if` 문으로 이미지에 설치된 실행 파일을 찾습니다. [이슈 3][issue3]에서 다룬 경우입니다.

```bash
cd /work/ISPD27-Contest
command -v openroad yosys kepler-formal python3
if ! test -x "$OPENROAD_EXE"; then
  export OPENROAD_EXE="$(command -v openroad)"
fi
"$OPENROAD_EXE" -version
df -h /work /tmp
df -i /work /tmp
```

도구가 빠졌거나 디스크 용량 또는 inode가 부족하면 여기서 멈춥니다. 준비가 됐다면 `mktemp`로 새 결과 디렉터리를 만들고 그 경로를 `root`에 저장합니다. **다음에 이어서 작업할 수 있도록 `printf`가 출력한 경로를 적어 두세요.** 이번에는 `eval.sh`에 AES 원본을 그대로 넣습니다.

```bash
root=$(mktemp -d /work/runs/session.XXXXXX)
printf 'Session directory: %s\n' "$root"
bash evaluator/eval.sh aes "$root/input"
head -4 "$root/input/summary.csv"
```

평가가 끝나면 `head -4`가 열 이름과 세 functional scene의 결과를 한 행씩 보여 줍니다. Corner 이름으로 [주최 측 CSV][aesb]에서 같은 행을 찾아 WNS와 TNS의 부호와 값, 위반한 endpoint 수를 비교하세요. Clock 주기는 `$root/input/final_timing/clocks.tsv`에서 확인합니다. 여기서는 평가 환경을 점검하려고 원본을 썼습니다. 실제 제출물은 설계를 변경해야 합니다.

이제 `$root/input`에서 세 종류의 파일을 차례로 읽습니다.

- `summary.csv`에서 **어느 조건에서 위반이 났는지** 찾습니다. WNS와 TNS의 단위는 ns입니다.
- `final_timing/endpoints.tsv`에서 **어느 pin이 얼마나 늦거나 일렀는지** 찾습니다. 여기서는 ps를 씁니다. CSV는 쉼표로, TSV는 탭으로 열을 구분합니다.
- 같은 디렉터리의 `.rpt` 파일에서 **그 pin까지 각 구간을 통과하는 데 걸린 시간**을 읽습니다.

BC 행에서 hold 위반 195곳을 확인했다면 같은 셸에서 [9절](#optimizer)의 명령을 이어서 실행합니다. 새 컨테이너에서 이어가려면 같은 폴더를 `/work`에 연결하고, 위의 도구 경로와 `OPENROAD_EXE`를 확인하는 명령부터 다시 실행합니다. 새 디렉터리를 만드는 `mktemp` 대신 `root=/work/runs/session.XXXXXX`를 입력하세요. `XXXXXX`에는 앞에서 출력된 경로 끝의 여섯 글자를 넣습니다.

여기서는 `eval.sh`로 원본만 평가했습니다. 아직 최적화 프로그램을 실행하지 않았으므로 CSV의 `runtime_s`만으로는 총점을 구할 수 없습니다. [9.3절의 실행기](#timed-run)는 최적화 프로그램 자체의 실행 시간(tool time)과 프로그램을 시작해 이후 검증까지 마치는 데 걸린 전체 시간(flow time)을 구분합니다.

<details class="ispd-proof" markdown="1">
<summary>입력 파일 이름이 .gz로 끝난다면?</summary>

AES와 JPEG의 functional 입력은 이미 압축이 풀려 있습니다. 압축된 입력은 원본 압축 파일을 남기고 두 파일을 한 번만 풀면 됩니다. 가령 JPEG scan은 `gunzip -k benchmarks/jpeg/scan/input.def.gz benchmarks/jpeg/scan/input.v.gz`를 실행합니다.

</details>

## 9. AES timing 보고서를 읽고 첫 번째 cell 고르기
{: #optimizer }

[8절의 AES 원본 평가](#run)에서 나온 보고서를 두 번 읽겠습니다. 먼저 BC hold를 위반한 [195곳](#public-data)을 확인하고, 위반 폭이 가장 큰 곳에서 신호가 몇 ps나 일찍 도착했는지 계산합니다. 그런 다음 WC에서 늦게 도착하는 신호를 앞당길 cell을 고릅니다. **같은 cell을 지나는 짧은 경로까지 빨라질 수 있습니다.** 처음에 살펴본 BC hold 결과가 이 부작용을 찾을 때 비교 기준이 됩니다.

### 9.1 위반 195곳을 확인하고 경로 하나를 따라가기

[최종 timing 보고서][tcl] 중 `endpoints.tsv`에는 각 endpoint에서 보고된 최악의 slack이 scene과 검사 종류별로 기록돼 있습니다. 1열이 `BC`이고 2열이 `hold`인 행을 고릅니다. 5열에서 음수의 개수를 세면 위반이 발생한 endpoint 수를 알 수 있습니다. 이 값들의 최솟값이 WNS, 합이 TNS입니다. WNS와 TNS를 1,000으로 나누면 ps에서 CSV와 같은 ns 단위로 바뀝니다.

Slack이 가장 작은 두 endpoint를 나란히 적어 둡니다. 첫 번째를 고치면 두 번째가 WNS를 결정할 수 있습니다. 나중에 무엇이 바뀌었는지 확인하려면 각 행의 pin 이름도 필요합니다.

**위반 수가 같아도 위반한 곳은 달라질 수 있습니다.** 그림 31A의 작은 회로에서는 처음에 G와 H가 hold를 위반했습니다. 수정 뒤에는 H가 통과한 대신 F에 새 위반이 생겼습니다. 두 번 다 위반한 G는 위반 폭이 1 ps 더 커졌습니다. 위반 수는 여전히 두 곳이고 WNS와 TNS는 모두 좋아졌습니다.

<figure class="ispd-plot" id="endpoint-rows">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/endpoint-rows.svg" alt="BC hold 위반이 G와 H에서 F와 G로 바뀐다. WNS는 −12 ps에서 −7 ps, TNS는 −18 ps에서 −8 ps가 된다." width="540" height="448">
<figcaption>그림 31A. 세 D pin을 이름으로 짝지어 비교하면 가장 큰 위반이 H에서 G로 옮겨 간 것을 볼 수 있습니다. WNS는 −12&nbsp;ps에서 −7&nbsp;ps로 좋아졌습니다. F에서 1&nbsp;ps, G에서 7&nbsp;ps가 부족하므로 새 TNS는 −8&nbsp;ps입니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Python 실습 - 행 순서가 달라져도 새 위반 찾기</summary>

두 표에서 BC hold만 골라 pin 이름과 slack(ps)을 짝지었습니다. 두 번째 표는 일부러 행 순서를 바꿨습니다. 위반한 pin의 집합끼리 비교하면 `new - old`는 새 위반, `old - new`는 해소된 위반, `old & new`는 두 번 다 위반한 pin입니다.

```python
before = {"F/D": 1, "G/D": -6, "H/D": -12}
after = {"G/D": -7, "F/D": -1, "H/D": 2}
assert before.keys() == after.keys()

def failing(report):
    return {pin for pin, slack in report.items() if slack < 0}

old, new = failing(before), failing(after)
print("New", sorted(new - old))
print("Fixed", sorted(old - new))
print("Still failing", sorted(old & new))
for report in (before, after):
    losses = [min(0, value) for value in report.values()]
    print("WNS", min(losses), "TNS", sum(losses), "ps")
```

```text
New ['F/D']
Fixed ['H/D']
Still failing ['G/D']
WNS -12 TNS -18 ps
WNS -7 TNS -8 ps
```

두 번째 표인 `after`에서 `"H/D": 2` 항목을 지우면 `assert`에서 멈춥니다. 행이 사라졌다는 사실만으로 위반이 해소됐다고 볼 수는 없습니다. 두 표가 같은 범위의 endpoint를 포함하는지, 같은 scene과 검사 종류를 읽었는지부터 확인합니다.

</details>

이제 AES로 돌아가 원본의 BC hold 결과를 집계합니다. 9.3절에서 변경한 설계를 평가한 뒤에도 이 표를 보관해 두고 같은 pin끼리 비교합니다.

<details class="ispd-proof" markdown="1">
<summary>터미널 실습 - 위반 개수와 hold slack이 가장 작은 두 endpoint 찾기</summary>

8절의 컨테이너 셸에서 `$root`가 원본을 평가한 디렉터리를 가리키는지 확인합니다. `awk`는 탭으로 구분한 표를 한 행씩 읽습니다. `$3`은 도착점(endpoint), `$4`는 출발점(startpoint), `$5`는 slack입니다. 집계 결과 다음에 slack이 가장 작은 두 행을 출력합니다. 마지막 두 명령은 각각 hold와 setup 보고서의 첫 70줄을 보여 줍니다.

```bash
timing="$root/input/final_timing"
cat "$timing/clocks.tsv"
head -n 3 "$timing/endpoints.tsv"
awk -F '\t' '
  $1 == "BC" && $2 == "hold" && $5 < 0 {
    v = $5 + 0
    total += v
    n++
    if (n == 1 || v < worst) {
      second = worst
      row2 = row1
      worst = v
      row1 = $0
    } else if (n == 2 || v < second) {
      second = v
      row2 = $0
    }
  }
  END {
    printf "%d endpoints, WNS %.6f ns, TNS %.6f ns\n", n, worst/1000, total/1000
    if (n >= 1) print row1
    if (n >= 2) print row2
  }
' "$timing/endpoints.tsv"
head -n 70 "$timing/BC_min_paths.rpt"
head -n 70 "$timing/WC_max_paths.rpt"
```

</details>

[주최 측이 공개한 AES 원본 결과][aesb]는 **위반 195곳, WNS 약 −0.018568 ns, TNS 약 −1.379746 ns**입니다. 직접 실행했다면 이 값과 비교해 보세요. 평가기는 WNS와 TNS를 timing engine에서 직접 가져옵니다. Endpoint 목록을 만들 때는 그룹당 경로를 최대 100만 개까지 조회하므로 대형 설계에서 합계가 다르면 먼저 목록이 잘렸는지 확인합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/timing-report.svg" alt="1열 BC, 2열 hold, 5열 음수인 행 195개에서 slack의 최솟값과 합을 구해 ps를 ns로 환산한다." width="540" height="434">
<figcaption>그림 32. 왼쪽은 최솟값을 구해 WNS를, 오른쪽은 합을 구해 TNS를 계산합니다. 각 행의 수치를 반올림하지 않고 계산한 뒤 단위를 ns로 바꿔 평가기 결과와 대조합니다.</figcaption>
</figure>

위에는 ns 단위로 소수 여섯째 자리까지만 적었습니다. [원본 CSV][aesb]의 BC hold WNS를 반올림하기 전에 ps로 환산하면 약 **−18.56813 ps**입니다. Clock 도착 시각과 hold 요구 시간이 그대로라면 이 경로에 더할 지연은 목표에 따라 두 가지로 계산할 수 있습니다.

- **이 경로의 hold 위반을 없애려면** 가장 이른 도착을 약 18.56813 ps 늦춰 slack을 0까지 올려야 합니다.
- **이 경로를 10 ps 허용치 안에 넣으려면** 10 ps를 넘는 부분인 약 **8.56813 ps**만큼 늦추면 됩니다. 예를 들어 8.57 ps를 더하면 slack은 약 −9.99813 ps가 됩니다. Hold 위반은 남아 있지만 이 경로는 허용치 안에 들어옵니다.

여기까지는 경로 하나의 계산입니다. 같은 D에 이르는 다른 경로나 다른 endpoint에 −10 ps보다 작은 slack이 남아 있으면 이 scene의 WNS 감점은 사라지지 않습니다. TNS 감점은 위반한 endpoint마다 최악의 slack 하나씩을 더해 계산합니다. 허용치 근처에서는 보고서의 값을 반올림하기 전에 판정하세요.

이제 `$root/input/final_timing` 아래의 두 [OpenSTA][sta] 보고서에서 지연을 바꿀 수 있는 구간을 찾습니다.

- **`BC_min_paths.rpt`**에는 빠른 조건에서 데이터가 일찍 도착하는 경로가 나옵니다. 위반한 195곳 중 하나를 골라 **어디에 지연을 더할지** 살펴볼 때 씁니다.
- **`WC_max_paths.rpt`**에는 느린 조건에서 데이터가 늦게 도착하는 경로가 나옵니다. [9.2절](#vt-step)에서 **어디의 지연을 줄일지** 고를 때 씁니다.

`BC_min_paths.rpt`에서 `Endpoint:`와 `Startpoint:`를 찾아 최악의 slack을 기록한 행의 3열과 4열과 대조하세요. 보고서 맨 앞에는 register 이름만 나오기도 하므로 경로 안의 pin 이름과 마지막 slack까지 확인합니다. 첫 70줄에서 경로가 끊기면 파일을 더 읽으세요. [평가기][tcl]는 상세 보고서에 그룹당 최대 20개 경로를 요청합니다. 동점이거나 목록이 잘렸다면 다른 경로가 보일 수 있습니다.

보고서의 `Delay`는 **그 구간에 걸린 시간**, `Time`은 **그 지점까지의 누적 시각**입니다. 보내는 register의 clock-to-Q부터 받는 쪽 D까지 `Delay`만 더하면 데이터 지연이 됩니다. 여기에 보내는 쪽 clock의 도착 시각을 한 번 더하면 데이터 도착 시각이 됩니다. `Time`을 전부 더하면 앞 구간을 여러 번 세게 됩니다.

`eval.sh`가 저장한 `.rpt`에는 중간 cell의 입력 pin이 따로 나오지 않습니다. 그래서 출력 pin의 `Delay`에는 앞쪽 배선과 cell을 지나는 시간이 합쳐져 있습니다. **저장된 보고서에서 합계는 읽을 수 있지만 그 행만으로 두 구간의 지연을 각각 알아낼 수는 없습니다.** 아래 예에서는 입력 pin까지 표시한 보고서와 비교합니다. 직접 상세 보고서를 만들려면 `eval.sh`가 끝난 뒤 별도로 OpenROAD에 설계를 불러와야 합니다.

그림 33과 33A는 AES 실측값 대신 손으로 따라가 볼 수 있는 예입니다. 그림 33은 [그림 7](#ispd-slack-window)과 총 지연은 같지만, [그림 6](#timing)의 AND를 거치는 경로를 그대로 옮기지 않고 buffer 하나와 배선 두 구간으로 단순화했습니다. Clock-to-Q 80 ps에 세 구간의 지연을 더하면 **데이터 지연은 770 ps**입니다. 출발 시각 100 ps를 더하면 **도착 시각은 870 ps**입니다.

<figure class="ispd-plot" id="path-ledger">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/path-ledger.svg" alt="L에 clock이 100 ps에 도착한다. 신호가 L/Q, U/A, U/Y, R/D에 도착한 시각은 차례로 180, 290, 610, 870 ps다." width="540" height="490">
<figcaption>그림 33. 파란색 배선 두 구간에서 각각 110&nbsp;ps와 260&nbsp;ps, 초록색 gate에서 320&nbsp;ps가 걸립니다. 보낸 쪽의 clock 입력에서 Q까지 걸린 80&nbsp;ps를 더하면 데이터 지연 770&nbsp;ps가 됩니다.</figcaption>
</figure>

예를 들어 U의 입력 `U/A`에 신호가 도착한 시각은 290 ps입니다. 같은 cell의 출력 `U/Y`로 넘어가는 데 320 ps가 걸립니다. 따라서 이 행의 `Delay`는 320 ps, `Time`은 290 + 320 = 610 ps입니다. 다음 cell의 `R/D`까지는 배선에서 260 ps가 더 걸립니다. 반면 기본 보고서에서는 `U/A` 행이 빠져 `U/Y`의 `Delay`가 110 + 320 = 430 ps로 표시됩니다.

$$
\begin{aligned}
A_D &= 100+(80+110+320+260)\\
    &= 870\ \mathrm{ps},\\
S_{\rm setup} &= 900-870=+30\ \mathrm{ps}.
\end{aligned}
$$

마감 시각 900 ps는 어떻게 정해졌을까요? 받는 쪽 R의 이번 clock edge는 140 ps에 도착합니다. **다음 edge**는 한 주기 뒤인 800 + 140 = 940 ps에 옵니다. Setup time 40 ps만큼 앞선 900 ps까지 D가 안정돼야 하므로 870 ps에 도착한 신호에는 30 ps의 여유가 있습니다.

<details class="ispd-proof" markdown="1">
<summary>Python으로 누적 도착 시각 계산하기</summary>

```python
arrival = 100
for pin, delay in [("L/Q", 80), ("U/A", 110), ("U/Y", 320), ("R/D", 260)]:
    arrival += delay
    print(pin, delay, arrival)
print("Setup slack", 900 - arrival, "ps")
```

```text
L/Q 80 180
U/A 110 290
U/Y 320 610
R/D 260 870
Setup slack 30 ps
```

320을 300으로 바꿔 보세요. 나머지 구간이 그대로라면 setup slack은 50 ps로 늘어납니다. 실제로 cell을 바꾸면 입력 부하와 출력 파형도 달라질 수 있으므로 앞뒤 구간의 지연을 다시 확인해야 합니다.

</details>

**Hold는 이번 edge에서 읽은 값을 지킬 수 있는지 검사합니다.** [그림 1D의 65 ps 경로](#first-edge)에서는 왼쪽 CK가 100 ps에 올라가고, Q가 바뀌기까지 25 ps, Q에서 D까지 40 ps가 걸립니다. 새 데이터가 **165 ps**에 도착합니다. 오른쪽 CK는 140 ps에 올라가므로 D는 140 + 35 = **175 ps**까지 이전 값을 유지해야 합니다. 신호가 너무 이르면 위반이므로 이번에는 도착 시각에서 유지 기한을 뺍니다. Hold slack은 165 − 175 = **−10 ps**입니다.

<figure class="ispd-plot" id="hold-ledger">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/hold-ledger.svg" alt="위쪽은 100 + 25 + 40 = 165 ps에 데이터가 도착한다. 아래쪽은 140 + 35 = 175 ps까지 기다려야 하므로 10 ps 부족하다." width="540" height="440">
<figcaption>그림 33A. 두 막대는 같은 clock 출발점에서 시간을 잽니다. 위쪽은 왼쪽 CK에서 Q가 바뀌기까지 25&nbsp;ps, Q에서 오른쪽 D까지 40&nbsp;ps가 걸립니다. 아래쪽은 오른쪽 CK에 도착한 뒤 35&nbsp;ps 동안 D를 유지해야 합니다.</figcaption>
</figure>

데이터 경로에만 20 ps를 더하면 새 데이터는 185 ps에 도착하고 hold slack은 185 − 175 = **+10 ps**가 됩니다. [그림 1C](#two-samples)에서는 왼쪽 CK가 올라간 순간을 0으로 잡았으므로 같은 도착 시각을 185 − 100 = 85 ps로 표시했습니다.

<details class="ispd-proof" markdown="1">
<summary>선택 실습: 설계를 불러온 OpenROAD에서 입력 pin까지 출력하기</summary>

아래 Tcl 명령은 **설계를 불러온 OpenROAD 세션 안에서** 실행합니다. 설계와 라이브러리를 읽고 mode, scene, SDC, propagated clock과 배선 RC까지 설정한 세션이 필요합니다. `-fields`에 `input_pins`를 추가하면 배선과 cell의 지연을 따로 읽을 수 있습니다. 저장된 보고서만 있다면 합계만 확인하고 9.2절로 넘어가세요.

Tcl은 OpenROAD에 명령을 내리는 언어입니다. `foreach`로 scene과 검사 종류를 하나씩 순회하면서 `max`로 늦은 경로를, `min`으로 이른 경로를 요청합니다. 평가기가 보고서를 만드는 과정은 [Tcl 코드][tcl]에서 볼 수 있습니다.

```tcl
foreach scene {BC TC WC} {
    foreach kind {max min} {
        report_checks -scenes $scene -path_delay $kind \
            -group_path_count 10 -endpoint_path_count 1 \
            -format full_clock_expanded -digits 6 \
            -fields {slew capacitance fanout input_pins}
    }
}
```

Scan 설계에서는 목록에 `BC_test TC_test WC_test`도 넣습니다. 각 endpoint에서 다음 순서로 읽어 봅니다.

1. Clock 주기, 기준이 되는 두 edge의 시각과 uncertainty를 확인합니다. 보고서의 원래 단위를 기록합니다.
2. Data path를 따라갑니다. 같은 instance의 입력 pin에서 출력 pin으로 이동하는 구간이 cell arc입니다. 다른 instance의 pin으로 건너가는 구간은 net arc입니다. 각 구간의 지연과 누적 도착 시각을 구분하고 clock-to-Q를 한 번만 계산합니다.
3. 배선에서 지연이 크게 늘어난 구간은 driver와 수신 pin을 찾고 전체 fanout과 부하를 확인합니다. Cell에서 크게 늘었다면 입력 신호의 전환 시간과 출력 부하를 함께 봅니다.
4. 보고서 끝의 arrival time과 required time으로 slack을 다시 계산합니다. 가장 이른 도착과 가장 늦은 도착을 결정하는 입력이 corner마다 달라질 수 있으므로 다른 corner에서도 같은 절차를 반복합니다.

이 명령은 그룹마다 최대 열 경로를, endpoint마다 최대 한 경로를 출력합니다. [10절](#rank-edits)처럼 **같은 D에 도착하는 두 번째 경로**까지 비교하려면 `-endpoint_path_count`를 2 이상으로 늘리고 `-group_path_count`도 충분히 크게 잡습니다. 짧은 목록은 경로를 읽는 데 유용하지만, TNS와 새 위반 수를 계산하려면 전체 endpoint 결과가 필요합니다.

</details>

### 9.2 Cell 하나의 threshold voltage 바꿔 보기

이제 **신호가 늦은 경로를 찾아내는 일**에서 **어느 cell을 바꿀지 결정하는 일**로 넘어갑니다. 앞의 Python 예제는 계산만 하고 평가기는 주어진 설계를 검사하므로 `solution`은 아직 비어 있습니다. 여기서는 직접 작성할 프로그램이 교체 후보를 고르고 결과를 검증하는 과정을 따라갑니다.
{: #vt-step }

**WC에서 setup을 위반하는 경로를 찾아 그 경로의 cell을 더 빠른 것으로 바꿔 봅시다.** 크기가 같고 VT가 더 낮은 cell을 고르면 기존 자리에 그대로 넣을 수 있습니다. 다만 같은 cell을 지나는 다른 경로에서는 BC에서 hold 여유가 이미 얼마 남지 않았을 수 있습니다. 교체를 확정하기 전에 이 경로들도 확인합니다.

`WC_max_paths.rpt`에서 setup slack이 음수인 경로를 하나 고릅니다. 그 경로에서 교체할 수 있는 combinational cell을 찾습니다. 예상 단축 시간이 큰 후보부터 하나씩 시험하고, 동점이면 instance의 전체 이름순으로 고릅니다.

다음은 AES 측정값이 아니라 **후보를 평가하는 방법을 보여 주는 가상의 경로 두 개**입니다. 그림 34에서 S로 가는 긴 경로와 H로 가는 짧은 경로는 같은 NAND를 지납니다. [4절](#moves)의 예처럼 NAND를 바꿔 WC에서 5.34 ps, BC에서 2.12 ps를 줄이고 다른 구간의 지연은 그대로라고 가정합니다. S의 WC setup slack은 **−4 + 5.34 = +1.34 ps**로 바뀌어 통과합니다. H의 BC hold 여유가 처음에 1 ps뿐이었다면 **1 − 2.12 = −1.12 ps**로 새 위반이 생깁니다.

H의 초기 여유가 3 ps였다면 0.88 ps가 남습니다. 반올림한 지연 값으로 계산하면 초기 여유가 2.12 ps 이상일 때 hold를 만족합니다. 반대로 H의 slack이 −1.12 ps가 되면 그 자체로 WNS 허용치를 넘지는 않지만, TNS에는 1.12 ps의 부족분이 더해집니다. 그래서 새 위반 수와 hold 감점은 따로 기록합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/vt-trial.svg" alt="같은 NAND를 바꾸면 S의 WC setup slack은 −4 ps에서 +1.34 ps로, H의 BC hold slack은 +1 ps에서 −1.12 ps로 바뀝니다." width="540" height="508">
<figcaption>그림 34. 빈 원은 교체 전, 색을 채운 원은 교체 후입니다. 두 신호가 모두 빨라지면서 S는 setup을 통과하지만 H에서는 새로 hold 위반이 생깁니다.</figcaption>
</figure>

첫 실험에서는 다음 기준으로 교체 후보를 거릅니다. **설계가 적법하고 전체 setup 점수가 오르며, 어느 scene에서도 hold 감점이나 전기적 제약 위반이 늘지 않아야 합니다.** 이 기준을 통과해도 전력과 실행 시간에 따라 총점은 떨어질 수 있습니다. 9.3절에서 총점까지 확인합니다.

**H에서 똑같이 1.12 ps가 모자라도 판정이 달라질까요?** 다른 endpoint들의 BC hold TNS를 −900 ps에서 −999.50 ps로 바꿔 보세요. H까지 더하면 각각 −901.12 ps와 −1,000.62 ps입니다. 두 번째 경우에만 [6절](#hold-limits)의 합계 허용치를 넘습니다. 이제 H의 초기 여유를 3 ps로 늘려 보세요.

{% include interactive/article-lab.html id="ispd-vt-trial" %}

<details class="ispd-proof" markdown="1">
<summary>새 위반 −1.12 ps가 실제로 채택 결정을 바꿀 때</summary>

[6절의 두 허용치](#hold-limits)를 이 교체에 적용해 봅시다. 다른 endpoint의 slack은 그대로이고, 이 scene에서 나머지 위반 중 가장 큰 폭은 8 ps라고 합시다. 새 위반 폭 1.12 ps는 8 ps보다 작으니 WNS는 −8 ps 그대로입니다.

- 기존 TNS가 −900 ps였다면 −901.12 ps가 됩니다. 합계가 1,000 ps 이내라서 TNS 감점도 늘지 않습니다. Setup과 전기적 제약 등 다른 조건을 확인할 수 있습니다.
- 기존 TNS가 −999.5 ps였다면 −1,000.62 ps가 됩니다. 0.62 ps만큼 허용치를 넘습니다. 이 실험에서는 **hold 감점이 늘면 교체를 되돌리므로** 이 후보는 탈락합니다.

어느 경우든 새 위반은 한 곳입니다. 판정이 갈린 이유는 **기존 위반 폭의 합**이 달랐기 때문입니다.

</details>

1. **교체 가능한 cell을 추립니다.** 보호 대상과 사용이 금지된 cell을 제외합니다. 라이브러리에서 교체 전후의 cell이 같은 교체 허용 그룹에 속하는지 확인합니다. 첫 실험에서는 기능과 pin 구성, site와 크기가 모두 같은 경우만 남깁니다.
2. **주변 경로의 지연 변화를 추정합니다.** 측정한 입력 slew와 출력 부하에 해당하는 지연을 교체 전후의 timing table에서 보간해 구합니다. 앞단 driver가 보는 부하가 얼마나 바뀔지 추정하고, 출력이 갈라지는 모든 경로에서 hold 여유를 확인합니다.
3. **한 번에 하나씩 바꿔 봅니다.** 설계 사본에서 instance 하나를 바꿉니다. 필요한 기생 성분을 갱신하고 모든 scene에서 timing을 다시 계산합니다. 최악의 경로나 corner가 바뀌었는지 살핍니다. 후보를 기각했다면 다음 후보를 시험하기 전에 기준 설계와 지표가 그대로인지 확인합니다.
4. **저장한 설계를 다시 검증합니다.** 후보의 DEF와 Verilog를 함께 내보냅니다. 로컬 실험에서는 [9.3절의 평가기](#timed-run)로 배치와 논리 기능을 검사하고 다시 배선한 뒤, 변경 전과 같은 조건에서 모든 scene을 평가합니다. 공식 평가기는 [최종 timing 검사][refresh] 때 새 프로세스에서 SPEF(Standard Parasitic Exchange Format)에 담긴 배선의 기생 성분을 다시 읽습니다.
5. **검증을 통과한 상태를 보관합니다.** 두 파일과 해시를 한 디렉터리에 넣고 검증을 통과한 뒤에만 그 디렉터리를 새 checkpoint로 지정합니다. 다음 변경이 실패하면 직전 checkpoint에서 두 파일을 함께 복원합니다. 통과한 변경본이 하나도 없으면 그 실행은 실패로 기록합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/checkpoint.svg" alt="검증을 마친 A의 DEF와 Verilog를 보존한 채 후보 B의 두 파일을 다시 읽어 배선하고 검증한다." width="540" height="407">
<figcaption>그림 35. 시간이 부족하거나 검사에 실패하면 A의 두 파일과 해시를 그대로 씁니다. B를 저장한 뒤 다시 읽어 검증까지 마쳐야 두 파일을 함께 교체합니다.</figcaption>
</figure>

후보를 고르는 규칙과 실제로 회로를 바꾸고 timing을 계산하는 코드를 분리하면, 점수가 예상과 다를 때 원인을 찾기 쉽습니다.

- **예측이 빗나갔는지** 보려면 같은 경로의 예상 지연과 재배선 후 실측 지연을 비교합니다.
- **다른 cell을 골라야 했는지** 보려면 [10절](#rank-edits)처럼 영향을 받은 모든 endpoint를 기준으로 후보들의 순위를 다시 매깁니다.
- **시간을 더 쓴 보람이 있는지** 보려면 [9.3절](#timed-run)에서 잰 시간으로 총점을 계산합니다. [11절](#compare-methods)에서는 AES에서 도구 시간과 전체 실행 시간이 같은 만큼 늘어난다고 가정하고, 0.010점의 이득이 왜 약 12.6초 만에 사라지는지 따져 봅니다.

<details class="ispd-proof" markdown="1">
<summary>탐색 루프와 반드시 확인할 세 가지 조건</summary>

다음 후보를 시험할 기준 설계(`parent`)와 마지막에 내보낼 설계(`best`)를 구분합니다. 예를 들어 setup 점수가 0.01점 올라도 전력에서 0.03점을 잃으면 차이는 −0.02점입니다. 이 후보를 다음 실험의 출발점으로 쓰더라도 앞서 검증한 더 좋은 설계를 덮어쓰면 안 됩니다.

비공개 설계에서는 실행 중에 알 수 있는 값만으로 점수를 추정합니다. `beats`는 두 설계를 같은 기준으로 비교하고 동점이면 기존 결과를 유지합니다. 이미 탐색에 쓴 시간은 어느 설계를 내보내도 되돌릴 수 없으므로 두 후보에 똑같이 반영합니다. 후보에 따라 달라질 이후의 배선 시간은 따로 추정합니다. 공개 참조 표는 로컬 실험의 사후 비교에 씁니다.

```text
parent = measure_input(all_scenes)
best = none
while enough_time_for_one_trial_and_export():
    choices = enumerate_legal_moves(parent)
    if choices is empty: break
    move = select(choices, parent.metrics, time_left)
    trial = evaluate_in_scratch(parent, move)
    retire_this_attempt(parent, move)
    if trial.incomplete or unsafe(trial): continue
    if insufficient_time_for_verification_and_export(): break
    checked = reload_route_verify(trial.files, all_scenes)
    if not checked.valid or not acceptable(checked, parent): continue
    # Keep an immutable pair of files plus the verified metrics.
    parent = checkpoint_pair(checked)
    if best is none or beats(parent, best, elapsed_so_far):
        best = parent
return best if best exists else failure
```

- 후보를 기각하면 기준 설계의 해시와 지표는 그대로여야 합니다. Timing 보고서가 누락되거나 시간이 초과되는 상황을 일부러 만들어 확인합니다.
- 채택 여부는 실제 출력 파일에 남은 변경 사항을 기준으로 판단합니다. 일부 변경만 되돌린 경우까지 포함해 시도한 개수와 최종 반영한 개수를 따로 기록합니다.
- Seed, 읽는 순서, thread 수와 동점 처리 기준을 고정했을 때 선택 순서가 재현되는지 확인합니다. 실제 경과 시간 때문에 중단 위치가 달라질 수 있다면 중단 사유도 따로 남깁니다.

마지막까지 동점이면 실행할 때마다 바뀌지 않는 instance ID로 순서를 정할 수 있습니다. 이미 아는 설계 이름이나 크기 조합, 저장해 둔 endpoint 목록을 순위 결정에 쓰지 않습니다.

</details>

### 9.3 출력 파일 검증과 실행 시간 측정
{: #timed-run }

실행할 프로그램이 없어도 [10절의 두 경로 비교](#rank-edits)는 손으로 계산할 수 있습니다. `solution`이 아직 비어 있다면 그 예제로 넘어가세요. 수정한 DEF와 Verilog만 있으면 아래 접힌 예제로 두 파일을 검증할 수 있습니다. **실행 시간을 반영한 총점**까지 구하려면 최적화 프로그램을 준비하고 실행기로 돌려야 합니다.

<details class="ispd-proof" markdown="1">
<summary>실행 시간을 재지 않고 저장해 둔 두 파일만 검증하기</summary>

**수정한 DEF와 Verilog 파일이 이미 있다면** 아래 두 경로를 실제 파일 경로로 바꿔 `eval.sh`로 검사합니다. 실행 시간까지 측정할 때는 이 명령을 건너뜁니다. 실행기가 도구를 돌린 뒤 결과 파일까지 검사합니다.

```bash
# Existing files only
bash evaluator/eval.sh aes "$root/recheck" \
  --def /path/to/aes.def --verilog /path/to/aes.v
```

</details>

**로컬 평가용 `run.sh`**입니다. [8절](#run)에서 버전을 고정한 [실행기][launcher]는 아래처럼 인자 네 개를 순서대로 전달합니다. `/work/solution`에 직접 만든 프로그램과 이 실행기에 맞춘 `run.sh`를 둡니다. 필요한 패키지는 미리 설치하세요. [최종 제출용 컨테이너](#delivery)에서는 인자를 받는 방식과 출력 파일명이 모두 달라집니다.

```text
run.sh <input_dir> <platform_dir> <output_dir> <top_module>
```

앞의 세 인자는 디렉터리의 절대 경로이고 네 번째는 Verilog의 top module 이름입니다. AES의 top module은 `aes_cipher_top`이지만 출력 파일명은 `aes.def`와 `aes.v`입니다. 출력 경로는 `OUTPUT_DEF`와 `OUTPUT_VERILOG`를 그대로 씁니다. `jpeg/scan`의 출력 파일명은 `jpeg_scan.def`와 `jpeg_scan.v`이지만 **참조 디렉터리**는 `jpeg/scan`처럼 슬래시를 유지합니다.

<details class="ispd-proof" markdown="1">
<summary>직접 만든 최적화기에 인자를 넘기는 run.sh 예시</summary>

아래 옵션을 받는 `my_optimizer`라는 실행 파일을 가정합니다. 실행기의 작업 디렉터리와 `run.sh`가 있는 위치가 다를 수 있어 스크립트가 있는 디렉터리에서 실행 파일을 찾습니다. 실제 최적화기는 공정 파일과 라이브러리, macro와 제약 조건을 읽고 DEF와 Verilog를 모두 만들어야 합니다.

```bash
#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 4
here=$(cd "$(dirname "$0")" && pwd)
exec "$here/my_optimizer" \
  --benchmark "$1" --platform "$2" --output-dir "$3" --top "$4" \
  --def "$INPUT_DEF" --netlist "$INPUT_VERILOG" \
  --mcmm "$MCMM_CONFIG" --tech-lef "$TECH_LEF" \
  --out-def "$OUTPUT_DEF" --out-v "$OUTPUT_VERILOG"
```

자식 프로세스에는 `BENCHMARK_DIR`, `PLATFORM_DIR`, `ADDITIONAL_LEFS`, `ADDITIONAL_LIBS`도 전달됩니다. 마지막 두 값은 콜론으로 구분된 목록이며 비어 있을 수도 있습니다. Hard macro가 있는 설계에서는 이 파일들도 읽어야 합니다. 임시 보고서는 최종 파일과 분리하고 부모 프로세스가 끝나기 전에 모든 worker의 작업을 마칩니다.

</details>

설치 후 컨테이너의 `/work/ISPD27-Contest`에서 다음 명령을 실행합니다. `$root`는 8절에서 만든 디렉터리입니다. 재실행할 때마다 `trial-01`을 새 디렉터리 이름으로 바꾸세요. `&&`로 명령을 연결했으므로 실행과 검증이 성공해야 채점하고, 채점까지 성공해야 결과를 출력합니다.

```bash
# Timed run from the checkout root, after setup
case_id=aes
run="$root/trial-01"
ref="evaluator/reference_results/$case_id"
python3 evaluator/run_submission.py "$case_id" "$run" -- \
  bash /work/solution/run.sh &&
python3 evaluator/score.py \
  --baseline "$ref/baseline.csv" \
  --candidate "$run/evaluation/summary.csv" \
  --reference "$ref/resizer.csv" \
  --runtimes "$run/evaluation/runtimes.json" \
  --output "$run/evaluation/score.json" &&
python3 -m json.tool "$run/evaluation/score.json"
```

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/launcher.svg" alt="Flow time에는 도구 실행과 이후 평가가 모두 들어간다. 채점 스크립트가 참조 파일과 측정 결과, 시간 기록을 읽는다." width="540" height="422">
<figcaption>그림 36. 초록색 구간은 최적화 프로그램이 끝날 때까지입니다. Flow time에는 그 뒤의 검증과 평가 시간도 들어갑니다. 마지막에 score.py를 따로 실행해 참조 파일과 측정 결과를 함께 읽습니다.</figcaption>
</figure>

마지막 명령이 출력한 `score`가 실행 시간까지 반영한 총점입니다. [6절](#score)에서처럼 `components`에서 setup과 전력을 합친 `ppa`, hold 감점과 실행 시간 항을 비교하고 `scenarios`에서 어느 조건이 달라졌는지 찾습니다.

예를 들어 BC hold가 달라졌다면 원본의 `$root/input/final_timing/endpoints.tsv`와 변경본의 `$run/evaluation/final_timing/endpoints.tsv`에서 BC hold 행만 고릅니다. 그림 31A처럼 pin 이름을 맞춰 보면 어느 위반을 고쳤고 어디에 새 위반이 생겼는지 알 수 있습니다.

`$run`에 있는 `tool.log`와 `evaluation.log`, `evaluation/` 아래의 `legality.json`, `summary.csv`, `final_timing/`, `runtimes.json`과 `score.json`을 확인합니다. 검증된 파일은 그대로 보관하세요. [채점 명령][eval]이 실패한 원인이 참조 경로 오류나 점수 파일명 중복뿐이라면 경로나 파일명을 고치고 `score.py`만 다시 실행하면 됩니다. 검증한 파일이 바뀌었거나 시간 기록이 없다면 새 디렉터리에서 최적화 프로그램의 실행부터 다시 잽니다.

<details class="ispd-proof" markdown="1">
<summary>도구는 정상 종료했는데 점수가 없을 때 어디부터 볼까</summary>

| 증상 | 먼저 확인할 것 |
|---|---|
| 필요한 두 파일이 없음 | 로컬 실행기가 지정한 `OUTPUT_DEF`와 `OUTPUT_VERILOG`에 썼는지, 현재 디렉터리가 달라져도 실행되는지 확인합니다. |
| 구조 검사 실패 | 새로 쓰려는 master의 허용 여부와 금지 패턴, 새 net 이름, 연결된 load와 신호 극성, 보호 대상, DEF와 Verilog의 일치 여부를 확인합니다. |
| 배치 검사 실패 | Cell이 겹쳤는지, row와 site가 맞는지, 배치 금지 영역을 침범했는지, 고정된 대상이 움직였는지 확인합니다. |
| Timing이 예상과 크게 다름 | ps와 ns, fF와 pF, Liberty를 읽는 순서, scene별 SDC, clock 전파와 최종 기생 성분을 다시 읽는 단계를 점검합니다. |
| 평가를 통과하고도 채점이 거절됨 | 완료 여부, scene 집합, 산출물 변경 여부, 참조 시간, 설계별 경로, 새 점수 파일 경로를 확인합니다. |

`eval.sh`만 실행하면 실행기가 측정한 시간이 없습니다. 규정상 적법하지 않은 결과를 처리할 때는 다른 팀의 측정값도 필요합니다. 로컬에서는 그 값을 알 수 없으므로 검증에 실패한 시도는 그대로 실패로 기록합니다.

</details>

## 10. 다음에 바꿀 cell은 어떻게 고를까?

9.2절에서처럼 NAND 하나를 교체한 뒤 검증까지 마쳤다고 합시다. 이 NAND를 지나는 경로의 setup slack이 여전히 가장 작다면 같은 gate를 조금 더 빠르게 만들어 WNS를 개선할 수 있을지도 모릅니다. 그런데 우리가 이 gate를 고를 때 본 건 **교체 전** 보고서입니다. 지금도 이 경로가 마감 시각을 가장 많이 넘길까요? **먼저 바뀐 회로에서 setup slack이 가장 작은 경로를 다시 찾습니다.** 방금 고친 gate를 지나지 않는 경로가 이미 마감 시각을 가장 많이 넘겼을 수도 있습니다. 그럴 때는 같은 gate를 더 빠르게 만들어도 WNS가 그대로입니다.
{: #rank-edits }

### 경로를 5 ps 줄였는데 WNS는 왜 1 ps만 좋아질까?
{: id="한-경로가-빨라져도-wns가-그대로인-이유" }

[그림 8A](#one-endpoint)에서처럼 두 경로 A와 B가 같은 register의 D에서 끝나는 예를 들어 보겠습니다. 그림 37에서는 A를 5 ps 단축하면 **원래 A보다 1 ps 일찍 도착하던 B가 이제 가장 늦습니다.** 그래서 setup WNS가 좋아지는 폭은 두 경로의 원래 차이인 1 ps뿐입니다.

두 경로의 마감은 같고, 나머지 경로의 slack은 모두 −39 ps보다 크다고 합시다. A의 NAND를 교체하기 전에는 A가 −40 ps, B가 −39 ps입니다. 교체하면 A는 −35 ps가 되지만 B는 여전히 −39 ps입니다. 두 값 중 작은 쪽을 고르면 WNS는 **−40 → −39 ps**로 바뀝니다.

TNS도 1 ps만 좋아집니다. 이 D에서 가장 나쁜 slack을 **한 번만** 더하기 때문입니다. 여기서 A만 5 ps 더 단축해도 B가 그대로라면 WNS와 TNS 어느 쪽도 더 좋아지지 않습니다. 다음으로 살펴볼 곳은 B입니다.

<figure class="ispd-plot" id="choose-edit">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/path-switch.svg" alt="A 경로의 slack은 −40 ps에서 −35 ps로 좋아지지만 B 경로가 −39 ps에 머물러 WNS는 1 ps만 개선된다." width="540" height="457">
<figcaption>그림 37. 두 경로의 목적지는 같은 register입니다. A에서 5&nbsp;ps를 줄인 뒤에는 B를 거친 신호가 가장 늦게 도착해 WNS가 1&nbsp;ps만 좋아집니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>보고서에서 경로가 바뀐 것과 예상한 만큼 빨라지지 않은 것을 어떻게 구별할까?</summary>

변경 전에는 slack이 가장 작은 경로(critical path)가 **어떤 pin과 arc를 어떤 순서로 지나는지** 기록합니다. Scene과 기준 clock edge, 신호가 올라가는지 내려가는지도 함께 적습니다. 출발점과 도착점이 같은 두 경로도 중간에 갈라질 수 있기 때문입니다.

변경 후에는 원래 경로 A와 새로 찾은 최악 경로를 나란히 봅니다. A의 slack이 −35 ps이고 최악 경로가 B라면 A에서 예상한 5 ps를 다 얻었습니다. A 자체가 −38 ps라면 A에서 2 ps밖에 못 줄인 것입니다. A를 따라가며 어떤 구간의 slew, 부하, 배선, clock 도착 시각이 예상과 달랐는지 확인합니다.

</details>

**한 gate가 여러 register로 신호를 보낸다면 어떨까요?** [9.2절](#vt-step)의 NAND처럼 목적지가 여럿이면 각 D에서 가장 작은 slack을 하나씩 뽑습니다. 한 gate를 바꿔 세 곳의 위반을 줄였다면 TNS에는 세 곳에서 얻은 이득이 모두 반영됩니다. WNS를 볼 때는 바꾼 gate와 무관한 D까지 확인합니다. 그중 한 곳이 새로 최악이 될 수도 있습니다.

TNS는 endpoint별 slack 중 음수만 더한 값입니다. 변경 후의 합계에서 변경 전의 합계를 빼면 그대로인 항은 사라집니다. 영향을 받은 endpoint의 집합을 A, 각 endpoint의 원래 slack을 Sᵢ, 변경 후 예상 slack을 S′ᵢ라고 두면 변화량은 다음과 같습니다.

$$
\Delta\mathrm{TNS}=\sum_{i\in A}
\left[\min(0,S'_i)-\min(0,S_i)\right].
$$

식의 A는 그림 37의 경로 이름과 달리 영향을 받은 endpoint의 집합입니다. 각 항에서 0과 slack 중 작은 쪽을 고르는 이유는 위반을 없앤 뒤 남는 여유를 TNS에 더하지 않기 위해서입니다. 예를 들어 slack이 −5 ps에서 +3 ps가 되면 8 ps를 단축했어도 TNS에는 0 − (−5) = **+5 ps**만 반영됩니다.

이번에는 같은 D로 들어오는 두 경로 대신 **서로 다른 endpoint 세 곳**을 비교합니다. 한 scene에서 D1, D2, D3의 setup slack이 차례로 −40, −38, −5 ps라면 WNS는 **−40 ps**, TNS는 **−83 ps**입니다. 원본 설계에 두 방법을 각각 적용해 봅시다. 방법 A는 D1만, 방법 B는 세 곳 모두 개선합니다. 여기서 A와 B는 그림 37의 경로 이름이 아니라 두 가지 변경 방법입니다.

| 변경 방법 | 변경 후 D1, D2, D3의 slack (ps) | WNS 개선 | TNS 개선 |
|---|---|---:|---:|
| A: D1만 20 ps 단축 | −20, −38, −5 | 2 ps | 20 ps |
| B: 세 곳 모두 8 ps 단축 | −32, −30, +3 | 8 ps | 21 ps |
{: .ispd-rows }

**지금은 WNS와 TNS 모두 B가 더 유리합니다.** A는 D1에서 20 ps를 줄여도 D2의 slack이 −38 ps 그대로라서 WNS는 2 ps만 좋아집니다. B는 WNS를 8 ps, TNS를 **8 + 8 + 5 = 21 ps** 개선합니다. D3에서 원래 부족했던 시간은 5 ps뿐이어서 그렇습니다. 실제로 변경을 확정하기 전에는 hold와 전력도 확인해야 합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/edit-ranking.svg" alt="D1, D2, D3를 비교하면 A는 WNS를 2 ps, TNS를 20 ps 개선합니다. B는 각각 8 ps와 21 ps 개선합니다." width="540" height="531">
<figcaption>그림 38. 맨 위의 원본을 기준으로 두 방법을 각각 비교하세요. D3의 slack이 −5&nbsp;ps에서 +3&nbsp;ps로 바뀌어도 0을 넘긴 3&nbsp;ps는 TNS 개선에 포함되지 않습니다.</figcaption>
</figure>

**어떤 경우에 A가 더 유리할까요?** D2의 초기 slack을 **−31 ps**로 바꿔 보세요. WNS는 A가 9 ps, B가 8 ps 개선합니다. TNS는 반대로 B가 21 ps, A가 20 ps 개선합니다. 둘 다 1 ps 차이인데 왜 A가 이길까요? 원래 부족했던 시간에 비하면 WNS에서 줄인 1 ps는 1/40이고, TNS에서 줄인 1 ps는 1/76이기 때문입니다. 이번에는 **−15 ps**로 바꿔 보세요. A를 적용한 뒤에도 D1의 slack이 가장 작아서 WNS도 −40 ps에서 −20 ps로 바뀝니다.

{% include interactive/article-lab.html id="ispd-edit-rank" %}

<details class="ispd-proof" markdown="1">
<summary>Python으로 두 방법의 순위가 바뀌는 조건 확인하기</summary>

리스트에 D1, D2, D3 순서로 값을 넣습니다. 반복문은 A와 B를 차례로 시험합니다. 반복문에 넣은 두 리스트는 각 방법으로 slack이 얼마나 늘어날지 나타냅니다. `zip`으로 원래 slack과 예상 증가량을 하나씩 짝지어 더합니다. 출력은 변경 후 slack 목록과 WNS, TNS의 변화량입니다. 단위는 모두 ps입니다.

```python
def metrics(slacks):
    negative = [min(0, s) for s in slacks]
    return min(negative), sum(negative)

base = [-40, -38, -5]
w0, t0 = metrics(base)

for gains in ([20, 0, 0], [8, 8, 8]):
    after = [s + g for s, g in zip(base, gains)]
    w, t = metrics(after)
    print(after, "ΔWNS", w - w0, "ΔTNS", t - t0)
```

```text
[-20, -38, -5] ΔWNS 2 ΔTNS 20
[-32, -30, 3] ΔWNS 8 ΔTNS 21
```

`base`의 가운데 값을 −38에서 −15로 바꿔 보세요. A를 적용한 뒤에도 −20 ps가 가장 작은 slack이므로 WNS가 20 ps만큼 온전히 좋아집니다. B가 TNS에서 1 ps 앞서지만 이번에는 **A의 setup 점수가 더 높습니다.** 원본의 WNS와 TNS는 각각 −40 ps와 −60 ps입니다. [6절의 식](#score)에서 작은 보정값을 생략하고 이 scene의 가중치 1/3을 곱하면 A는 (20/40 + 20/60) / 3 ≈ **0.278점**, B는 (8/40 + 21/60) / 3 ≈ **0.183점**입니다.

</details>

한꺼번에 여러 곳을 바꿀 때 각 후보의 예상 이득을 단순히 더하면 같은 위반을 두 번 셀 수 있습니다. 두 후보가 각각 같은 endpoint의 위반 5 ps를 해소할 수 있다면 **둘을 함께 적용해도** 그곳에서 얻는 TNS 개선은 최대 5 ps입니다. 두 변경이 같은 뒷단 gate의 slew에 영향을 주거나 그 gate의 지연을 결정하는 입력을 바꿀 수도 있습니다.

이럴 때 **conflict graph**를 그리면 함께 시험할 후보를 고르기 쉽습니다. 후보마다 점을 하나씩 찍습니다. 같은 instance를 고치거나 같은 net을 나누는 후보끼리 선을 잇습니다. 같은 배치 위치를 쓰거나 같은 critical endpoint에 영향을 줄 때도 연결합니다. 예상 이득이 큰 후보 중 서로 선으로 이어지지 않은 것들을 골라 **묶음 전체를 적용한 결과를 다시 측정합니다**. 서로 무관해 보이는 gate도 배선 자원을 두고 경쟁할 수 있기 때문입니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/conflicts.svg" alt="공통 배선을 바꾸는 B는 각 분기의 A, C와 충돌한다. 충돌 그래프에서 A와 C 사이에는 선이 없다." width="540" height="436">
<figcaption>그림 39. 위는 실제 연결이고 아래는 변경 후보 사이의 충돌 관계입니다. 여기서는 직접 영향을 주는 endpoint가 겹치는 경우만 연결했습니다. A와 C 사이에 선이 없어도 A의 입력 capacitance가 달라지면 둘을 구동하는 B의 부하가 바뀌어 C 쪽 timing까지 달라질 수 있습니다.</figcaption>
</figure>

Hold를 고칠 때도 같은 계산으로 어디에 지연을 더할지 가늠할 수 있습니다. Scene마다 위반 폭이 가장 큰 두 곳과 전체 위반 폭의 합을 살펴봅니다. AES처럼 WNS 감점이 큰 설계에서 최악의 두 곳이 비슷하게 나쁘다면 두 곳을 모두 고쳐야 WNS가 눈에 띄게 좋아질 수 있습니다. JPEG처럼 TNS 감점이 큰 설계에서는 작은 위반을 여러 곳에서 줄이는 편이 유리할 수 있습니다.

**Hold에 3 ps가 부족하다면 지연을 얼마나 더하면 될까요?** R/D의 BC hold slack이 −3 ps이고 WC setup slack이 +10 ps라고 합시다. 가장 일찍 도착하는 경로만 3 ps 늦추면 충분할까요? 같은 D로 오는 다른 경로의 hold slack이 −1 ps라면, 그 경로가 그대로인 한 R/D에는 여전히 1 ps가 부족합니다.

그래서 그림 39A에서는 **두 경로가 합쳐지는 AND 뒤의 공통 배선**에 buffer를 넣습니다. 두 corner에서 R/D로 들어오는 모든 경로가 똑같이 b ps씩 늦어지고, clock과 다른 endpoint에는 영향이 없다고 가정합니다. 그러면 BC hold slack은 b − 3, WC setup slack은 10 − b가 됩니다. 두 조건을 모두 만족하려면 지연을 **3 ps 이상, 10 ps 이하**로 더해야 합니다.

<figure class="ispd-plot" id="hold-window-cost">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/hold-window-cost.svg" alt="AND 출력과 R/D 사이에 buffer를 넣어 두 경로를 함께 늦춥니다. 지연을 3 ps 더하면 hold와 setup slack이 각각 0 ps와 +7 ps, 16 ps 더하면 +13 ps와 −6 ps입니다." width="540" height="616">
<figcaption>그림 39A. 두 경로 모두 점선으로 표시한 buffer를 거칩니다. 아래 그래프의 각 행에서 R/D의 BC hold와 WC setup을 함께 비교합니다. 3 ps를 더하면 hold slack은 정확히 0 ps이고 setup에는 7 ps가 남습니다. 점이 0보다 왼쪽에 있으면 해당 조건을 위반합니다.</figcaption>
</figure>

16 ps를 더하면 hold slack은 +13 ps가 되지만 이 D에서 회복하는 hold TNS는 여전히 3 ps뿐입니다. 반면 setup은 10 − 16 = **−6 ps**로 새 위반이 생깁니다. 실제 buffer의 지연은 corner마다 다르므로 **BC에서는 3 ps 이상 늦췄는지, WC에서는 10 ps를 넘지 않았는지** 각각 검사합니다. 다른 scene과 같은 net의 나머지 갈래도 확인합니다.

<details class="ispd-proof" markdown="1">
<summary>Dynamic programming으로 buffer를 넣을 위치 계산하기</summary>

배선 트리와 buffer를 놓을 수 있는 위치가 정해졌다고 합시다. Setup을 개선하려 할 때는 각 가지에서 먼저 계산을 끝내고, 두 가지가 만나는 곳에서 그 결과를 다시 쓸 수 있습니다. 이런 풀이법을 **dynamic programming**이라고 합니다. [van Ginneken의 알고리즘][vg]을 단순화한 예로 수신단부터 driver 쪽으로 거슬러 올라가 보겠습니다.

어느 지점에서든 그 뒤쪽에 buffer를 배치하는 방법마다 두 값을 기록합니다. **C**는 여기서 구동해야 할 부하입니다. **Q**는 모든 수신단에 제시간에 도달하려면 늦어도 몇 ps까지 이 지점에 신호가 와야 하는지를 나타냅니다. 수신단에서는 각각 pin capacitance와 required time입니다. 여기서 Q는 시각을 뜻하므로 대회 점수 Q와 구분해 주세요.

Driver에 한 단계 더 가까워진 지점의 값에는 프라임(′)을 붙입니다. R<sub>w</sub>와 C<sub>w</sub>는 배선 한 구간의 저항과 capacitance입니다. C<sub>in</sub>은 buffer의 input capacitance이고, d<sub>b</sub>(C)는 부하가 C일 때의 buffer 지연입니다.

$$
\begin{aligned}
\text{wire}\quad & C'=C+C_w,\\
& Q'=Q-R_w(C+C_w/2),\\
\text{fork}\quad & C'=C_1+C_2,\\
& Q'=\min(Q_1,Q_2),\\
\text{buffer}\quad & C'=C_{\rm in},\\
& Q'=Q-d_b(C).
\end{aligned}
$$

분기점에서는 두 갈래의 부하를 더하고, 두 마감 시각 중 이른 쪽을 택합니다. 배선을 거슬러 갈 때는 4절의 Elmore delay만큼 마감 시각을 앞당깁니다. Buffer 자체에도 지연이 있지만, buffer를 넣으면 앞단의 driver는 buffer 입력만 구동하면 됩니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/tree-dp.svg" alt="두 갈래를 합치면 부하가 5 fF, 허용 도착 시각이 90 ps가 된다. Driver 입력의 허용 시각은 buffer가 없으면 63 ps, 있으면 69 ps다." width="540" height="538">
<figcaption>그림 40. 수신단 두 곳에서 출발해 driver 쪽으로 거슬러 올라갑니다. 이 예에서는 buffer가 12&nbsp;ps를 더하지만 driver가 보는 부하는 7&nbsp;fF에서 1&nbsp;fF로 줄어듭니다. 1&nbsp;fF당 3&nbsp;ps씩 총 18&nbsp;ps를 아껴 setup 여유가 6&nbsp;ps 늘어납니다.</figcaption>
</figure>

그림 40의 수신단에서 출발해 봅시다. 분기점에서 두 부하의 합은 2 + 3 = 5 fF이고 마감 시각은 100 ps와 90 ps 중 이른 90 ps입니다. 배선에서 2 fF가 더해지고 1 × (5 + 2/2) = 6 ps가 걸립니다. 1 kΩ × 1 fF가 1 ps이기 때문입니다. 따라서 배선의 시작점에는 늦어도 **84 ps**까지 신호가 도착해야 합니다.

- **Buffer가 없으면** driver가 7 fF를 구동합니다. Driver 입력의 마감 시각은 84 − 3 × 7 = **63 ps**입니다.
- **Buffer를 넣으면** 12 ps가 더 걸리는 대신 driver가 구동할 부하가 1 fF로 줄어듭니다. Driver 입력은 84 − 12 − 3 × 1 = **69 ps**에 도착해도 됩니다.

각 위치에서 buffer를 넣는 경우와 넣지 않는 경우를 모두 검토합니다. 부하가 커져도 지연이 줄지는 않는다고 합시다. 한 후보가 다른 후보보다 부하가 작거나 같고 마감 시각은 늦거나 같다면, setup만 고려할 때는 그 후보만 남겨도 됩니다. 트리의 시작점에서 driver 지연을 뺀 뒤 마감 시각이 가장 늦은 후보를 고릅니다. 각 단계의 선택을 기록해 두면 거꾸로 따라가며 buffer를 놓을 위치를 찾을 수 있습니다.

Hold까지 고려하면 이 기준으로 후보를 버리기 어렵습니다. 더 빠른 경로가 데이터를 너무 일찍 전달할 수 있기 때문입니다. 여러 scene의 조건, 입력 slew, 전력, 실제 배치할 공간까지 따지면 비교가 더 복잡해집니다. 실전에서는 복잡한 net에 이 계산을 적용해 후보를 몇 개로 추린 뒤 각각의 timing과 배치를 검증할 수 있습니다.

</details>

### 어느 시점에 전체 평가를 돌려야 할까?

새 규칙을 채택하기 전에는 **빠른 계산으로 걸러 낸 후보 중에 실제로는 더 좋은 후보가 있었는지** 전체 평가로 확인합니다. 탐색 중에 모든 후보를 매번 배선부터 채점까지 다시 검사하면 몇 개만 시험하고도 시간이 다 갈 수 있습니다. 그래서 별도의 비교 실험에서 빠른 계산을 어디까지 믿어도 될지 측정합니다.

예상 순위가 높은 후보, 통과 기준에 가까운 후보, 탈락한 후보 중에서 무작위로 뽑은 일부를 모아 표본을 만듭니다. **이 표본 안에서는** 탈락한 후보도 아래 네 단계를 끝까지 거칩니다. 그래야 빠른 평가와 전체 평가의 순위를 같은 후보끼리 비교할 수 있습니다.

| 평가 단계 | 확인할 값 | 놓치기 쉬운 것 |
|---|---|---|
| 저장한 경로와 library 조회 | 경로 지연의 예상 변화량 | 새로 드러나는 critical path |
| 근사 RC로 timing graph 갱신 | 다른 endpoint의 slack 변화량 | 실제 배선과 legality |
| 변경본을 다시 읽고 모든 scene의 timing과 배치와 배선 검사 | 저장한 설계를 다시 읽고 배선한 뒤에도 남은 이득 | 공식 평가 절차와의 차이 |
| 깨끗한 환경에서 공식 스크립트 실행 | 실행 시간까지 반영한 총점 변화 | 비공개 설계와 최종 평가 장비 |
{: .ispd-rows }

**그림 41에서 top-10 recall이 80%라는 말은 전체 평가로 찾은 상위 10개 중 8개를 필터가 남겼다는 뜻입니다.** 이 표본에서 필터는 1위를 남겼지만 2위와 7위를 놓쳤습니다. 분모는 전체 평가의 상위 10개입니다. 필터를 통과한 후보 중 몇 퍼센트가 상위권인지 알려면 필터가 모두 몇 개를 통과시켰는지도 알아야 합니다.

그렇다고 **점수도 20% 손해 봤다는 뜻은 아닙니다.** 통과한 후보를 전부 다시 평가해 하나만 고른다면 이 예에서는 여전히 1위를 고릅니다. 반대로 1위와 7위를 놓쳐도 recall은 80%지만 최선은 2위가 됩니다. 이때 잃은 점수는 1위와 2위의 실측 이득 차이입니다. 그래서 전체 1위와 통과한 후보 중 1위의 점수 차이, 탈락한 후보 중 가장 큰 이득, 좋아질 것으로 예측했지만 실제로는 나빠진 비율을 따로 기록합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/top-recall.svg" alt="전체 평가에서 상위 10위에 든 후보 중 빠른 필터가 2위와 7위를 놓치고 여덟 개를 남겼다." width="540" height="356">
<figcaption>그림 41. 표본을 정밀 평가 결과순으로 놓고 빠른 필터가 무엇을 남겼는지 표시했습니다. 상위 10개 중 2위와 7위를 놓쳤으므로 top-10 recall은 80%입니다. 빠진 두 후보에서 필터가 놓친 공통점을 찾아봅니다.</figcaption>
</figure>

좋은 후보를 잘 골라도 검증에 시간이 오래 걸리면 몇 개만 적용하고 끝날 수 있습니다. 후보를 고르는 능력과 시간 안에 완성한 설계의 점수를 구분하려면 두 번의 비교가 필요합니다.

## 11. 변경 개수를 맞출까, 실행 시간을 맞출까?
{: id="11-같은-개수로-비교할까-같은-시간으로-비교할까" }

**어느 규칙이 더 좋은 cell을 고르는지 보려면 실제로 바꾼 개수를 맞춥니다. 제출할 도구를 고르려면 같은 시간을 줍니다.** 예를 들어 1분 안에 규칙 A로는 cell 20개를, 규칙 B로는 50개를 바꿀 수 있다고 합시다. B가 더 높은 점수를 얻었다면 더 좋은 cell을 골랐을 수도 있고, 30개를 더 바꾼 덕을 봤을 수도 있습니다.
{: #compare-methods }

두 규칙 모두 같은 회로에서 출발해 같은 종류의 VT 교체만 한다고 합시다. 다음은 두 비교에서 승자가 달라지는 가상의 예입니다.

1. **각각 20개를 교체한 시점**에 멈춰 검증합니다. 시간 비용을 빼기 전의 점수 Q₀가 A는 0.060점, B는 0.040점이라면 교체 개수가 같을 때는 **A가 0.020점 앞섭니다**.
2. **각각 60초**를 주면 A는 여전히 20개로 Q₀가 0.060점이고, B는 50개로 0.090점에 도달한다고 합시다. 시간 비용이 둘 다 0.010점이라면 총점 Q는 A가 0.050점, B가 0.080점입니다. 이번에는 **B가 0.030점 앞섭니다**.

<figure class="ispd-plot" id="matched-trials">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/matched-trials.svg" alt="교체 20개로 맞추면 실행 시간을 제외한 점수는 A 0.060점, B 0.040점이다. 60초씩 주면 총점은 A 0.050점, B 0.080점이다." width="540" height="428">
<figcaption>그림 41A. 막대가 길수록 점수가 높습니다. 위쪽에서는 두 규칙의 첫 20개를 비교합니다. 아래쪽에서는 제한 시간 안에 검증까지 마친 변경을 모두 반영하고 시간 비용도 뺍니다.</figcaption>
</figure>

두 번째 비교에서 시간 비용을 똑같이 놓은 것은 계산을 단순하게 하기 위해서입니다. 실제로는 한쪽이 일찍 끝나거나 평가기가 한 설계의 배선을 다시 잡는 데 더 오래 걸릴 수 있습니다. **같은 시간 한도**를 주되, [6절](#score)의 시간 비용은 실행마다 실제로 잰 tool time과 flow time으로 계산합니다.

어느 쪽이 이겼는지 알았다면 그 차이를 만든 선택을 하나씩 분리해 볼 차례입니다. 저는 두 도구가 모두 적법한 결과를 낼 때부터 아래 순서로 실험하겠습니다. 각 실험에서 무엇을 고정하고 어떤 결과가 나오면 새 규칙을 포기할지 먼저 정합니다.

| 실험 | 고정할 것 | 바꿀 것 | 판단 근거 |
|---|---|---|---|
| 1. Setup이 좋아진 이유 찾기 | 같은 원본 gate, 변경 한 건 | Threshold voltage를 낮추는 방법과 drive strength를 키우는 방법 | 앞단의 부하 변화와 hold를 반영한 뒤 남은 이득 |
| 2. 후보 선택 기준 비교 | 변경 종류와 실제 변경 개수 | 최악 경로부터 고르는 방법과 여러 endpoint의 예상 이득으로 순위를 매기는 방법 | Setup에서 얻은 점수에서 전력과 hold로 잃은 점수를 뺀 값 |
| 3. Hold 복구 | Setup을 최적화한 직후의 회로와 시간 한도 | Net 전체에 buffer를 넣는 방법과 그림 15처럼 한쪽에만 넣는 방법 | Hold 감점 H의 감소량, setup 변화, ΔQ₀, 새 ERC 위반과 overflow |
| 4. 갱신 주기 | 변경 개수 상한과 실행 시간 한도 | 처음 정한 순위를 유지하거나, 몇 개씩 묶어서 바꿀 때마다 또는 한 개를 바꿀 때마다 순위 갱신 | Timing 갱신에 든 시간까지 반영한 총점 변화 |
| 5. 일반화 | 모든 설정과 중단 규칙 | 개발에 쓰지 않은 회로 계열과 scan mode에서 실행 | 모든 설계에서의 적법성 검증 결과와 낯선 설계에서도 같은 변경으로 얻은 이득 |
{: .ispd-rows }

변경 개수는 최종 출력에 남은 것만 셉니다. 한쪽에서 적격 후보가 17개뿐이었다면 세 개가 부족했다는 사실을 남기고 양쪽 모두 17개로 다시 비교합니다. 시간 한도를 맞출 때는 최종 검증과 파일 출력까지 그 안에 마쳐야 합니다.

실행 시간은 점수에도 직접 영향을 줍니다. AES에서 timing을 한 번 더 계산한 덕분에 시간 비용을 빼기 전의 점수 Q₀가 0.010점 올랐다고 합시다. 도구 실행 시간과 전체 실행 시간이 똑같이 늘어난다면 [7절 표의 초당 비용](#design-costs)으로 계산한 손익분기점은 0.010 / 0.0007955 ≈ **12.6초**입니다. 15초가 더 걸렸다면 총점 변화는 0.010 − 15 × 0.0007955 ≈ **−0.0019점**입니다. 배선 시간까지 달라졌다면 두 시간의 실측 차이를 각각 채점식에 넣어야 합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/runtime.svg" alt="시간을 빼고 0.010점을 얻은 경우 추가 시간이 약 12.6초이면 손익이 같아지고 15초이면 약 0.0019점을 잃는다." width="540" height="436">
<figcaption>그림 42. AES에서 tool time과 flow time이 똑같이 늘어난다고 가정했습니다. 가로축에서 약 12.6초를 넘기면 timing을 다시 계산해 얻는 이득보다 시간 비용이 더 큽니다.</figcaption>
</figure>

이번에는 timing을 몇 번 다시 계산하든 **시간 비용을 빼기 전의 점수는 총 0.010점 오른다**고 가정합니다. 한 번에 5초씩 걸릴 때 두 번과 세 번을 비교해 보세요. 다음에는 두 번으로 되돌리고 배선에만 5초를 더 써 보세요. 전체 실행 시간은 세 번 계산할 때와 같아도 도구 자체의 실행 시간은 다릅니다.

{% include interactive/article-lab.html id="ispd-runtime" %}

마지막 실험에서는 **한 설계에서 얻은 이득이 다른 회로에서도 이어지는지** 확인합니다. 그림 43처럼 공개 회로 네 계열 중 한 계열을 검증용으로 남겨 두고 나머지 세 계열로 규칙을 개발합니다. 규칙을 확정한 뒤에만 남겨 둔 계열을 평가합니다. 검증용 계열을 바꿔 가며 네 번 반복합니다.

이때 AES와 AES scan은 한 계열로 묶습니다. JPEG도 마찬가지입니다. Scan 설계는 원본과 논리 회로의 상당 부분을 공유하므로 경로를 무작위로 나누면 거의 같은 회로가 개발용과 검증용에 모두 들어갈 수 있습니다. 공개된 회로가 네 계열뿐인 만큼 설계별 결과와 점수가 가장 크게 떨어진 사례를 함께 봐야 합니다. 실제 순위는 비공개 설계 여덟 개가 결정합니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/generalization.svg" alt="공개 설계를 네 그룹으로 나눠 한 번에 한 그룹씩 검증한다. AES와 JPEG는 각각 scan 버전과 묶고 비공개 설계 여덟 개는 따로 둔다." width="540" height="474">
<figcaption>그림 43. 한 열이 실험 한 번입니다. AES와 AES scan처럼 회로 상당 부분을 공유하는 설계를 한 그룹으로 묶어야 검증할 회로를 개발 중에 미리 보는 일을 피할 수 있습니다.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>실패한 실행까지 포함해 매번 남길 기록</summary>

| 구분 | 다음 실험에 필요한 기록 |
|---|---|
| 실행 식별 | 코드 버전과 로컬 수정분, 명령, seed, image digest, 설계, 입력과 설정의 해시 |
| 환경 | 호스트 아키텍처, CPU 할당량과 thread 수, 메모리 한도, 실행 전후 시스템 부하, 물리 메모리 사용량의 최댓값(peak RSS), 남은 디스크 공간과 파일 생성에 쓸 수 있는 inode 수 |
| 결정 | 기준 설계 파일의 해시, scene별 요약, 적격 후보 수, 제안한 변경과 실제 반영한 변경, 예상 변화량, 기각 사유, 최종 해시 |
| 측정 | Scene별 setup과 hold WNS/TNS, 위반이 새로 생기거나 해소된 endpoint, dynamic/leakage power, ERC 위반 합계, overflow, 평균 변위, 검증 로그 |
| 시간 | 설계 로딩, 초기 STA, 순위 계산, 변경, 갱신, 출력, 검증에 각각 걸린 경과 시간과 CPU 시간, 도구 실행 시간과 전체 flow 시간 |
| 결과 | 항목별 점수 차이, 총점, 불확실한 부분, 실패 원인, 다음 결정 |

무엇이 잘못됐는지 찾으려면 scene, 검사 종류, endpoint의 전체 이름이 일치하는 항목끼리 대조합니다. 경로를 비교할 때는 clock과 transition 정보까지 남깁니다. 기존 위반 다섯 곳이 사라지고 여섯 곳에서 새로 위반이 생기면, 총개수는 하나만 늘어도 실제로 달라진 곳은 열한 곳입니다.

가령 한 scene의 hold 위반 목록이 `{A/D, B/D, C/D}`에서 `{A/D, X/D, Y/D}`로 바뀌었다고 합시다. 개수는 세 곳으로 같지만 B와 C는 해소됐고 X와 Y에는 새 위반이 생겼습니다. 양쪽에 남은 A의 slack이 좋아졌는지도 따로 비교해야 합니다.

같은 장비에서 대조군과 후보를 차례로 실행합니다. 실행 시간에 따라 승패가 갈릴 수 있다면 순서를 뒤집어 반복합니다. 같은 설계를 읽어 들이는 단계까지 느려졌다면 시간 차이가 전부 후보 때문이라고 단정하기 어렵습니다.

오래 걸렸던 실행을 기준으로 검증과 파일 출력에 필요한 시간을 미리 확보합니다. 시스템 시각이 바뀌어도 거꾸로 가지 않는 monotonic clock으로 경과 시간을 잽니다. 검증과 출력에 쓸 시간을 남기고도 다음 시험을 끝낼 수 있을 때만 새 후보를 시도합니다.

실행에 60초를 쓸 수 있고 검증과 출력에 8초를 남겨야 한다고 합시다. 이미 48초가 지났다면 더 쓸 수 있는 시간은 60 − 48 − 8 = **4초**입니다. 다음 후보를 시험하는 데 6초가 걸린다면 여기서 탐색을 멈춥니다. 검증을 통과한 설계 중 예상 점수가 가장 높은 `best`에서 DEF와 Verilog를 함께 내보냅니다. 마지막으로 채택한 설계(`parent`)가 항상 `best`인 것은 아닙니다.

</details>

### 앞으로는 어떤 문제가 중요해질까?

주최 측이 [대회 설명서][rules]에 명시한 핵심 목표는 setup TNS 개선입니다. 저는 그 목표를 좇다 보면 결국 **언제 timing을 다시 계산할지**가 중요한 선택이 될 것으로 봅니다. 한 번 더 계산하면 다음에 고를 cell이 달라질 수 있습니다. 앞의 AES 예에서 보았듯, 그 선택으로 얻은 0.010점도 12.6초를 더 쓰면 거의 사라집니다.

세부 가중치는 Alpha 이후에 정할 예정입니다. 2026년 12월 14일 기준으로 설계별 점수 여덟 개를 최종 순위에 어떻게 반영할지는 [공개 논의][weights]에서 아직 결론이 나지 않았습니다. 가중치를 곱하기 전의 측정값을 보관해 두면 출력이 그대로일 때는 가중치가 바뀌어도 최적화기를 다시 실행하지 않고 점수를 계산할 수 있습니다.

**제 예상으로는** 초반에 감점이 가장 큰 위반을 찾아 고치는 것만으로도 점수가 크게 오를 수 있습니다. 그다음부터는 한 곳을 바꿀 때 다른 endpoint의 slack이 어떻게 달라질지 예측하는 능력이 중요해집니다. 그림 37처럼 최악 경로가 바뀌면 처음에 매긴 순위가 금세 쓸모없어질 수 있습니다. 이런 변화가 가끔 일어나는 설계라면 처음 정한 순위를 끝까지 쓰거나 매번 갱신하는 것보다 몇 개씩 묶어서 고친 뒤 timing을 다시 계산하는 편이 유리할 수 있습니다. [11절 표](#compare-methods)의 4번 실험에서 이 예상을 확인할 수 있습니다. Critical path가 거의 바뀌지 않는다면 자주 갱신해도 시간만 들 것입니다.

[LEGO-Size][lego]는 gate sizing을, [BUFFALO][buffalo]는 buffering을 다룹니다. 이 대회에서 학습 모델을 쓴다면 허용된 후보 중 어느 것부터 정밀한 timing 분석을 해 볼지 예측하는 문제로 시작해 볼 만합니다. 매번 **상태(state)**로 변경 전 경로의 slack과 부하를, **행동(action)**으로 어느 cell을 무엇으로 바꿨는지를, **보상(reward)**으로 실제 점수 변화를 기록합니다. 기각한 시도와 소요 시간도 남깁니다. 실측 점수가 없는 후보는 해당 칸을 비워 둡니다. 평가에 실패해 점수 변화를 모르는 경우와, 평가를 마쳤지만 변경 전후 점수가 같은 경우는 다르기 때문입니다.

예를 들어 그림 44의 같은 후보 목록을 세 방법에 줍니다. **고정 규칙**은 처음 정한 순위를 따르고, **적응형 규칙**은 바뀐 slack을 반영해 순위를 갱신합니다. **학습 모델**은 앞서 기록한 사례로 후보의 기대 이득을 예측합니다. 세 방법이 같은 후보를 고르고 그 뒤의 처리도 같다면, 더 오래 고민한 만큼 시간 비용만 늘어납니다. 선택이 다르다면 같은 시간 안에 각 방법이 검증을 마친 설계의 총점을 비교합니다.

GPU를 쓸지 정하기 전에 어느 단계에서 시간이 많이 드는지부터 측정합니다. 모델을 불러오고 입력 특징을 계산하고 데이터를 GPU로 옮겨 추론하는 시간까지 셉니다. 전체 100초 중 90%인 90초가 배선에 들어간다고 합시다. 배선 시간이 그대로라면 나머지 10초를 모두 없애도 속도는 100/90 ≈ **1.11배**가 한계입니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/policy.svg" alt="고정 규칙, 적응형 규칙, 학습 모델에 같은 후보와 같은 검증 예산을 준다." width="540" height="475">
<figcaption>그림 44. 세 방법 모두 같은 회로 상태에서 출발합니다. 검증을 통과한 변경의 효과를 비교하고, 학습 모델은 입력 특징을 계산하고 추론하는 시간까지 포함해 실행 시간을 잽니다.</figcaption>
</figure>

## 12. 로컬 실험에서 제출까지
{: #delivery }

[1절](#contest-task)에서 본 DEF와 Verilog는 **설계 하나를 처리한 결과물**입니다. 팀이 제출하는 것은 처음 보는 설계에서도 두 파일을 만드는 **프로그램과 실행 환경**입니다. [12월 30일 개정 지침][submission]에 따라 둘을 Linux 컨테이너 이미지 하나(Apptainer/Singularity `.sif`)에 담습니다. 아래는 [주최 측 일정][contest]에 맞춰 준비하는 예입니다.

| 주최 측 일정 | 행사 | 추천 준비 사항 |
|---|---|---|
| 2026년 10월 5일, 11월 7일 | 1차 공개에 이어 전체 설계 배포 | Scan 설계와 macro가 있는 설계를 포함해 원본 지표 재현 |
| 2026년 12월 5일 | 등록 마감 | 팀 정보와 공식 안내 수신 경로 확인 |
| 2027년 1월 11일 | Alpha | 독자 알고리즘 하나로 SIF에서 유효한 결과 두 파일 생성 |
| 2027년 2월 15일 | Beta | 채점 설정 재확인, 대형 설계 시험, 동일 예산으로 여러 정책 비교 |
| 2027년 3월 20일 | 최종 제출 마감, Anywhere on Earth 기준, 연장 없음 | 최종 이미지로 다시 실행하고 제출 파일 검증 |
| 2027년 4월 2일 | 결과 발표 | 제출 전에 내린 예측과 비공개 평가 결과 대조 |
{: .ispd-rows }

주최 측은 [12월 15일 공지](https://github.com/ABKGroup/ISPD27-Contest/commit/18ef4478ee634419672158ca2b848cf6133cca28)에서 대회 설명서의 결과 발표일을 3월 31일에서 4월 2일로 변경했습니다.

**실행할 때 어떤 파일이 오갈까요?** 주최 측은 [제출 지침][sif]에 따라 이미지 안의 `/opt/run.sh`를 실행합니다. [9절의 로컬 실행기](#timed-run)와 달리 세 디렉터리를 이름으로 지정합니다.

```text
/opt/run.sh --design <design_dir> --platform <platform_dir> --output <output_dir>
```

`--design`과 `--platform`은 읽기 전용입니다. 설계 파일은 `design_dir` 안의 `benchmark.json`에 적힌 상대 경로로 찾습니다. 결과를 쓸 수 있는 곳은 `--output`으로 지정한 디렉터리입니다. AES든 JPEG든 여기에 **`output.def`와 `output.v`**를 만들어야 합니다. 로컬 실험처럼 `aes.def`와 `aes.v`를 쓰면 프로그램이 정상적으로 끝나도 주최 측이 결과를 읽을 수 없습니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/delivery.svg" alt="제출한 SIF 안의 /opt/run.sh가 설계와 platform을 읽고 output.def와 output.v를 만듭니다. 제출한 이미지의 SHA-512를 별도로 보냅니다." width="540" height="462">
<figcaption>그림 45. 팀이 제출하는 파일은 SIF 하나입니다. 주최 측이 입력 설계를 바꿔 가며 같은 이미지를 실행할 때마다 두 결과 파일이 새로 생깁니다.</figcaption>
</figure>

**실습 장비와 최종 평가 장비는 다릅니다.** [대회 설명서 §3.3.3과 §4][submission]에 따르면, 자격을 갖춘 팀이 정상 작동하는 Alpha를 제출하면 Purdue Anvil의 A100으로 연습할 기회를 얻을 수 있습니다. 최종 평가는 Apptainer에서 진행하며, GPU는 **H100 NVL 한 장을 MIG로 나눈 절반(40 GB VRAM)**입니다. CPU는 물리 16코어/스레드, 메모리는 64 GB, 디스크는 이미지까지 포함해 200 GB입니다. GPU를 쓴다면 CUDA 13.1.0 이하가 필요합니다. 현재 도구 실행 시간 상한은 7시간입니다. Alpha 이후 도구와 전체 flow의 시간 제한을 모두 다시 확인하세요.

<details class="ispd-proof" markdown="1">
<summary>등록한 팀을 위한 제출 전 점검</summary>

1. [공식 안내][sif]에서 권장하는 `udxs/ispd27:v2`를 출발점으로 삼아 필요한 실행 파일과 패키지를 이미지에 포함합니다. 이미지 크기 상한은 **64 GiB**입니다. 평가 중에는 인터넷을 쓸 수 없고 설치나 컴파일에 별도 시간을 주지 않습니다.
2. 이미지 안에 있는 `/opt/run.sh`에 실행 권한이 있는지 확인합니다. 개발 장비의 파일이나 캐시 없이 위 명령으로 AES를 실행한 뒤, 빈 출력 디렉터리를 새로 만들어 다른 설계도 실행합니다. 두 번째 결과에 AES의 cell 이름이 남는다면 고정 경로나 이전 실행의 임시 파일을 확인하세요.
3. 각 결과 쌍의 top module과 clock 연결, 논리적 동등성, 배치, 모든 scene을 검사합니다. 시간 한도를 일부러 줄여 중단시켜도 새 DEF와 이전 Verilog가 섞이지 않는지, 배선 도중 메모리와 디스크 사용량이 한도를 넘지 않는지도 확인합니다.
4. 시험을 마친 이미지에 `shasum -a 512 team.sif`를 실행합니다. `team.sif`는 실제 파일명으로 바꾸세요. [제출 지침 §4][submission]에 따라 이 파일을 팀별 HTTPS 주소로 올리고, 파일이 같은지 대조할 **SHA-512 checksum**을 `ispd2027contest@gmail.com`으로 보냅니다. 이미지를 다시 만들었다면 새 파일로 검증하고 checksum도 다시 계산합니다.

</details>

### 첫 번째 clock edge로 돌아가서

처음에 본 센서의 측정값은 `0, 1, 1, 0`이었습니다. 왼쪽 Q에는 이번 값이, 오른쪽 Q에는 직전 값이 남아야 두 출력이 [`00 → 10 → 11 → 01`](#arrival-detector)로 바뀝니다. 그래야 `rose`가 **0 → 1 → 0 → 0**이 되어 같은 물체를 한 번만 셉니다. 지켜야 할 것은 첫 번째 1이 들어왔을 때 오른쪽에 남아 있는 **이전의 0**입니다.

왼쪽에서 첫 번째 1을 읽는 순간을 0 ps로 놓으면 오른쪽 CK는 40 ps와 840 ps에 올라갑니다. [그림 1D](#first-edge)의 오른쪽 D는 **40 + 35 = 75 ps**까지 0을 유지한 뒤 **840 − 40 = 800 ps**까지 1로 바뀌어야 합니다.

센서 회로에서는 65 ps에 도착하던 신호를 20 ps 늦추면 이전 값 0을 지킬 수 있습니다. [3절](#timing)의 회로는 여기에 한 가지 조건이 더 있습니다. 서로 다른 register에서 출발한 **두 경로**가 AND에서 합쳐집니다. AND 뒤에 buffer를 넣으면 짧은 경로의 65 ps뿐 아니라 긴 경로의 770 ps에도 지연이 더해집니다. 둘 다 20 ps씩 늦어지면 도착 시각은 각각 **85 ps와 790 ps**입니다. Hold와 setup에 **10 ps씩** 여유가 남습니다.

<details class="ispd-proof" markdown="1">
<summary>주기를 늘릴 때와 skew를 50 ps, 55 ps로 늘릴 때의 차이</summary>

이 두 시각 중 clock 주기를 늘려서 늦출 수 있는 쪽은 다음 edge의 setup 마감뿐입니다. [실습](#timing)에서 skew와 추가 지연은 40 ps와 20 ps로 두고 주기를 800 ps에서 850 ps로 늘려 보세요. Setup 여유는 10 ps에서 60 ps로 늘지만, 이번 0을 지켜야 하는 시각은 여전히 75 ps입니다. 반면 skew가 커지면 오른쪽 CK의 두 edge가 모두 늦어져 hold 여유가 줄어듭니다.

주기를 800 ps로 두고 데이터 경로에 지연을 20 ps 더한 경우입니다. Skew가 40 ps에서 50 ps가 되면 **hold slack은 정확히 0**이 됩니다.

s = 50 ps일 때 데이터 경로의 최대 지연은 770 + 20 = 790 ps, 최소 지연은 65 + 20 = 85 ps입니다. 3절의 두 식에 대입해 봅시다.

- Setup slack = 800 + 50 − 40 − 790 = **20 ps**.
- Hold slack = 85 − 50 − 35 = **0 ps**.

s = 55 ps일 때 hold slack은 85 − 55 − 35 = −5 ps입니다. 추가 지연을 20 ps에서 25 ps로 늘리면 hold slack은 (65 + 25) − 55 − 35 = **0 ps**, setup slack은 800 + 55 − 40 − (770 + 25) = **20 ps**입니다.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/skew-recap.svg" alt="추가 지연을 20 ps로 두고 skew를 40 ps에서 55 ps로 늘리면 setup slack은 10 ps에서 25 ps로 커지고 hold slack은 10 ps에서 −5 ps로 줄어든다." width="540" height="421">
<figcaption>그림 46. 데이터 경로에 20&nbsp;ps를 더한 상태에서 두 선을 오른쪽으로 따라가 보세요. Skew가 50&nbsp;ps일 때 hold 여유가 사라집니다. 빨간 점에서 데이터 지연을 5&nbsp;ps 더 늘리면 hold는 0&nbsp;ps로 돌아오고 setup은 20&nbsp;ps가 남습니다.</figcaption>
</figure>

</details>

[그림 17](#ispd-ppa-tradeoff)의 F/D도 **주기 800 ps, skew 40 ps**에서 같은 계산을 따릅니다. 작은 buffer는 20 ps를 더해 두 조건을 모두 만족시킵니다. Drive strength가 큰 buffer는 8 ps만 더하므로 1이 65 + 8 = 73 ps에 도착합니다. 0을 지켜야 하는 75 ps까지 여전히 2 ps가 모자랍니다.

**작은 buffer로 위반을 없애면 대회 점수도 오를까요?** 이 scene에서 F/D만 hold를 위반했고 나머지 경로와 scene의 결과가 같다면 **timing 점수는 그대로입니다.** 위반이 한 곳뿐이라 원래 hold WNS와 TNS는 모두 −10 ps였습니다. [채점식](#hold-limits)에서 WNS 위반 폭은 허용치 10 ps와 정확히 같고, TNS 위반 폭은 허용치 1,000 ps보다 작습니다. 둘 다 처음부터 감점이 없었습니다. Setup은 변경 전후 모두 통과합니다. 그 밖에 달라진 것이 칩 전체의 dynamic power 증가뿐이라면 오히려 총점은 떨어집니다.

[AES에서 위반이 195곳에서 7곳으로 줄었을 때](#public-data)는 원래 두 허용치를 모두 넘었기 때문에 BC hold에서 **0.412158점**을 되찾았습니다. 두 예를 가른 것은 위반을 몇 곳 없앴느냐보다 **가장 큰 부족분과 전체 부족분이 각각 허용치를 얼마나 넘었느냐**입니다.

실제로 F/D에 buffer를 넣으면 G/A로 신호를 보내는 쪽의 부하도 바뀝니다. 그래서 변경한 DEF와 Verilog를 다시 읽고 모든 scene에서 두 갈래를 함께 확인합니다. **신호를 얼마나 늦춰야 하는지는 그 경로에서 계산하고, 변경을 남길지는 칩 전체의 timing과 전력, 배치와 배선, 실행 시간을 합쳐 판단합니다.**

[power-metrics]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/metrics.py#L98-L103
[clock-skew]: https://ocw.mit.edu/courses/6-004-computation-structures-spring-2009/7a5ce30a411c6b755cc53e6bf9ff0306_MIT6004s09tutor07sol.pdf#page=12
[capture]: https://computationstructures.org/notes/sequential_logic/notes.html
[cts-wire]: https://openroad.readthedocs.io/en/latest/main/openroad/cts/README.html
[ff-timing]: https://cdrdv2-public.intel.com/653636/an042.pdf#page=1
[contest]: https://github.com/ABKGroup/ISPD27-Contest
[symposium]: https://ispd.cc/ispd2027/
[y12]: https://www.ispd.cc/contests/12/ispd2012_contest.html
[y13]: https://www.ispd.cc/contests/13/ispd2013_contest.html
[wire13]: https://www.ispd.cc/contests/13/ACM%20International%20Symposium%20on%20Physical%20Design%202013.pdf
[y25]: https://www.ispd.cc/contests/25/index.html
[y26]: https://vlsicad.ucsd.edu/Publications/Conferences/421/c421.pdf
[rules]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/ISPD27-Contest-Description.pdf
[submission]: https://github.com/ABKGroup/ISPD27-Contest/blob/e35709861578c82c70a35757b739aa72bad774fc/ISPD27-Contest-Description.pdf
[sif]: https://github.com/ABKGroup/ISPD27-Contest/blob/e35709861578c82c70a35757b739aa72bad774fc/docker/README.md#submission-format-sif
[vg]: https://research.ibm.com/publications/buffer-placement-in-distributed-rc-tree-networks-for-minimal-elmore-delay
[trident]: https://vlsicad.ucsd.edu/Publications/Conferences/304/c304.pdf
[lr]: https://www.mdpi.com/2227-7080/9/4/92
[sta]: https://github.com/The-OpenROAD-Project/OpenSTA
[mcmm]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/benchmarks/aes/mcmm.tcl
[legality]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/legality.py
[protected]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/legality.py#L306-L323
[blocked]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/legality.py#L324-L350
[cloning]: https://github.com/ABKGroup/ISPD27-Contest/issues/7#issuecomment-7423585595
[clarify]: https://github.com/ABKGroup/ISPD27-Contest/issues/5#issuecomment-7293650684
[libraries]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/platform/asap7/util/libraries.tcl
[bench]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/benchmarks/README.md
[scan]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/benchmarks/README.md#scan-mode
[units]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/benchmarks/README.md#constraints-and-libraries
[scorer]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/score.py#L143-L229
[config]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/config/scoring_config.json
[times]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results/aes/runtimes.json
[aesb]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results/aes/baseline.csv
[aesr]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results/aes/resizer.csv
[references]: https://github.com/ABKGroup/ISPD27-Contest/tree/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results
[snapshot]: https://github.com/ABKGroup/ISPD27-Contest/tree/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0
[docker]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/docker/README.md
[entry]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/docker/entrypoint.sh
[issue3]: https://github.com/ABKGroup/ISPD27-Contest/issues/3
[launcher]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/run_submission.py#L51-L96
[eval]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/README.md
[tcl]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/evaluation.tcl
[refresh]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/refresh_timing.py
[weights]: https://github.com/ABKGroup/ISPD27-Contest/issues/4#issuecomment-7293096007
[lego]: https://research.nvidia.com/labs/electronic-design-automation/publication/lu2025ispd/
[buffalo]: https://research.nvidia.com/labs/electronic-design-automation/publication/lu2025buffalo/
[cell-groups]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/third_party/displacement/asap7_equivalent_cell_list.csv
[nldm]: https://github.com/ABKGroup/ISPD27-Contest/tree/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/platform/asap7/lib/NLDM
[road]: https://openroad.readthedocs.io/en/latest/main/README.html
[odb]: https://openroad.readthedocs.io/en/latest/main/openroad/odb/README.html
[rsz]: https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html
[asap7]: https://github.com/The-OpenROAD-Project/asap7
