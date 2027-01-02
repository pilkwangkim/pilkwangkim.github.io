---
title: "What Does Compression Actually Reduce? - From Shannon Entropy to LLMs"
description: "Three copies of a train announcement compressed to 31 bytes. Changing the platform number on the last line took the file to 33 bytes. If 8 and 9 take up exactly the same space, why did the file grow?"
date: 2026-12-16 09:00:00 +0900
categories: [Information Theory]
tags: [search-algorithms, information-theory, arithmetic-coding, compression, cross-entropy, entropy, language-models, python]
topic: search-algorithms
lang: en
translation_key: from-compression-to-llms
math: true
interactive_labs: [compression, surprisal]
pin: false
image:
  path: /assets/img/posts/2026-12-14-compression/cover.png
  alt: "The same train log, ABACABAD, takes 16 bits with two bits per symbol and 14 with a Huffman code that assigns one bit to A, the most frequent symbol. Here the average length matches the Shannon entropy of the distribution, 1.75 bits per symbol."
  width: 1600
  height: 1000
  mobile_path: /assets/img/posts/2026-12-14-compression/cover-mobile.png
  mobile_width: 960
  mobile_height: 1320
  fit: contain
  hide_caption: true
---

> K742 열차는 8번 승강장에서 출발합니다. K742 열차 이용객은 8번 승강장으로 와 주세요.
>
> Train K742 will leave from platform 8. Passengers for K742, please go to platform 8.

You’ve heard the same announcement twice at the station. A little later, the loudspeaker crackles into life a third time.

> K742 열차는 …

Which platform will it be? If you’re already standing on platform 8, you might put your bag down and tune out the rest. But if the next number you hear is **9**, you’ll have to pick that bag right back up.

The digits 8 and 9 each occupy one byte in UTF-8. Yet after two identical announcements they tell a passenger quite different things. Could that difference show up in the size of the file the station sends to the departure board?

I made two files, each containing three lines of the Korean announcement. In one, the train always leaves from platform 8. In the other, the platform changes to 9 on the last line. That means replacing both 8s on that line. Each file takes **342 bytes**, including the line breaks.

I ran the transmitter and the departure board separately on one computer, with the same language model already installed at both ends. The two files shrank to **31 bytes and 33 bytes**. The board recovered both texts exactly without ever seeing the originals.

![Train K742 stays on platform 8 in one file and moves to 9 in the other. The compressed files measure 31 and 33 bytes.](/assets/img/posts/2026-12-14-compression/fig-intro.svg){: width="920" height="608" }
_Figure 1. Each digit stands for one announcement. Both Korean files start at 342 bytes. Replacing both 8s on the last line with 9s adds two bytes to the compressed file._

Here’s the curious part. Just before the first 9, the model put more than 99.8% of the probability on 8. If the board saved space by filling in the likeliest digit on its own, the passenger would be waiting at the wrong platform. **With such a confident prediction going so badly wrong, how did the board end up displaying a 9?**

## 1. What the board already knows

The station has assigned the train a platform. The corresponding space on the board is still blank. How much information it takes to put a 9 there depends on what the board already knows.

Suppose the train can use any of eight equally likely platforms numbered 2 through 9. Tell the board which half of the list to keep, which pair in that half, then which member of the pair. Agree to send 0 for the left half and 1 for the right. Platform 9 takes `111`. If both ends already know that K742 uses either 8 or 9, the final `1` suffices. If both have a confirmed assignment to platform 9, the platform number needs no further transmission.

![Platform 9 takes 111 among eight possible platforms, 1 among two, and no bits when the board already knows the answer.](/assets/img/posts/2026-12-14-compression/fig-choices.svg){: width="920" height="584" }
_Figure 2. Each platform number sits above its code. The destination stays the same in every row. What the board already knows determines how many bits it needs._

The answer was 9 in all three cases. What changed was **the set of possibilities the receiver still had to distinguish**. This is the starting point of [Shannon’s account of communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). At one end, a particular message has been selected. At the other, someone has to identify it. How much that message matters to a passenger is a separate question.

It pays to specify exactly what we want back. A single `1` might be enough for a sign that displays only the platform. An archive of announcements has to distinguish “please go to” from “please proceed to”. To reconstruct the whole line from the platform number, both ends would have to know the exact wording, spaces and line breaks. **A lossless code pairs a way of describing the source compactly with a way of recovering it exactly from that description.**

### 1.1 The price of “same again”

Suppose the board remembers the last line it displayed. We can agree on a wonderfully cheap way to send the next one. A single binary digit, either a 0 or a 1, is a **bit**. Eight bits make a byte.

- On `0`, display the previous line again.
- On `1`, read a fresh line up to and including its line break and display it.

We send a 1 followed by the first line. At 114 bytes for the line, that costs $1+114\times8=913$ bits. The second announcement takes a single 0. If the third is identical, the total comes to 915 bits. But change just the platform on the last line and we owe another 913 bits for that line, bringing the total to 1,827 bits.

![The first line starts with a 1. Two repeat flags give 915 bits in total. A new third line takes the total to 1,827 bits.](/assets/img/posts/2026-12-14-compression/fig-11.svg){: width="920" height="472" }
_Figure 3. Each 1 introduces an entire line, including the platform number. A change in the last announcement replaces the repeat flag 0 with 913 bits._

Where did we lose so much? The instant we said “something changed”, we gave up the chance to say **what stayed the same**. The board already has the train number, the word “platform” and the polite request at the end.

The board needn’t even know that a line has 114 bytes. After a `1` it reads until the next line break. After a `0` it copies its saved line. The bit that chooses between those instructions counts towards the total. A useful test of any proposed saving is to sit at the receiving end and work out the next instruction using only what has arrived so far.

If the platform were all that ever changed, we could agree to send just the new number. Then someone wants to add a delay in minutes or directions around a lift under repair. Can we give the familiar parts a short description without redesigning the form every time?

There’s one requirement. We must get the original back exactly, even when our forecast fails. That’s **lossless compression**. Our little scheme already qualifies. An unfamiliar line just costs us an extra bit.

<details markdown="1">
<summary>Could we make every file shorter?</summary>

Try shortening every three-bit file. There are eight of them, from `000` to `111`. There are only seven shorter names, even if we count the empty string.

![Eight three-bit inputs map to seven shorter strings. Two arrows meet at 11.](/assets/img/posts/2026-12-14-compression/fig-d01.svg){: width="920" height="502" }
_Figure 3a. Even counting the empty string leaves one input without a unique code. Tracing the two lines back from 11 leads to both 110 and 111. The receiver cannot tell which one was sent._

| Length | Available bit strings | Count |
|---:|:---|---:|
| 0 | Empty string | 1 |
| 1 | `0`, `1` | 2 |
| 2 | `00`, `01`, `10`, `11` | 4 |
{: .compression-table }

Give eight files seven names and at least two files must share a name. When the receiver gets that name, which original should it return? We run out of names even if it costs nothing to tell where the file ends. For files of $n$ bits, the number of shorter names is

$$
1+2+\cdots+2^{n-1}=2^n-1
$$

which is always one short of the $2^n$ originals.

</details>

The station pays by the day. It can afford to spend a few extra bits on messages it hardly ever sends. **Shortening the messages it sends most often could bring down the day’s bill.** Here’s our first need for a prediction. Which messages will come up most often?

### 1.2 Four reports, four names of different lengths

Imagine running the displays for the whole station. For each departure we first need to say what happened. A platform change would need a new number, a delay might need a duration, and so on. For now let’s count just the **cost of identifying the status**. Both ends know the order of the trains. Assume for this example that the statuses are independent and have the following probabilities.

| Status | Probability | Fixed length | New code |
|:---|---:|:---:|:---:|
| A On time | $1/2$ | `00` | `0` |
| B Delayed | $1/4$ | `01` | `10` |
| C Platform change | $1/8$ | `10` | `110` |
| D Cancelled | $1/8$ | `11` | `111` |
{: .compression-table }

This morning’s log reads `ABACABAD`. With four possibilities, we originally used 2 bits to distinguish each symbol. Write out the same log in the new code underneath it.

```text
   A  B  A   C  A  B  A   D
  00 01 00  10 00 01 00  11
   0 10  0 110  0 10  0 111
```

Each of the four As saves us 1 bit. B costs the same as before. We spend 1 extra bit apiece on C and D. The total comes to $16-4+2=14$ bits. By chance, this morning’s frequencies match the model’s probabilities exactly. Had all eight trains been cancelled, the new code would have taken 24 bits. Now we can see which messages pay for the savings on average.

![In ABACABAD, four As save four bits, while C and D each add one.](/assets/img/posts/2026-12-14-compression/fig-12.svg){: width="920" height="528" }
_Figure 4. Each block marks a one-bit change from the fixed-length code. The four bits saved on A cover the longer codes for C and D with two bits to spare._

Today we saved two bits. To predict our savings on future mornings, we need **both the probability of each symbol and the length of its codeword**. Per hundred trains we expect to save 50 bits on the 50 on-time departures and spend an extra 25 on the 25 changes and cancellations combined. That’s a saving of a quarter of a bit per train. We never used the order of the reports. So far we use the same codebook whatever happened to the preceding train.

But there are spaces between the groups of digits in that third line. Who paid to send the spaces?

### 1.3 A code you can read without spaces

What actually travelled down the wire was `01001100100111`. Read it one digit at a time from the left. The first `0` settles the matter. It’s A. No other symbol starts with `0`. The next digit is `1`, which leaves three possibilities. Read one more digit. If you have `10`, that’s B. If you have `11`, read exactly one more digit to tell C from D. Each time you finish a symbol, go back to the top of the tree.

![Leaves for symbols A, B, C and D in a binary tree and the interval assigned to each leaf](/assets/img/posts/2026-12-14-compression/fig-01-prefix.svg){: width="920" height="740" }
_Figure 5. Every choice of branch halves the remaining width. A takes half of the full interval, B a quarter, and C and D an eighth each._

The bit string assigned to a symbol is its **codeword**. In a **prefix code**, no codeword forms the beginning, or **prefix**, of any other codeword. In our tree we placed symbols only at the leaves, the points with no branches below them. Reaching a leaf tells you a symbol is complete without having to peek at the next digit.

Could we shorten C to `11` as well? If D keeps `111`, a receiver that has read `11` won’t know whether to write down C or wait for one more bit. In fact, `1110` could mean D followed by A, or C followed by B. Both readings give two symbols, so even telling the receiver the symbol count won’t clear this up.

We’ve located the boundaries between symbols. The receiver still needs a way to recognise the end of the whole message. We could share a timetable listing eight trains for the morning, send the length of the transmission, or reserve a symbol to mark the end. Some of those 31 bytes at the start of our story do this job.

Read the cheapest symbol, A, and we can move straight on to the next train. It’s rather like using `0` to repeat a whole line. This time even a `1` leaves us only one or two more bits to read, depending on how often the three other reports occur.

<details markdown="1">
<summary>How to build a Huffman tree from the probabilities</summary>

Start with the code columns covered up. Pair the two least frequent symbols, C and D. If we put off the last question that distinguishes them, we can treat the pair as a single symbol of probability $1/4$. B also has probability $1/4$, so merge it with the pair to get $1/2$. We’re left with a single question at the top of the tree that separates A from everything else. Work backwards through the merges, putting a 0 and a 1 on the branches at each fork, and we get the code in the table.

![Combining C and D gives a quarter, adding B gives a half, and adding A completes the tree.](/assets/img/posts/2026-12-14-compression/fig-d02.svg){: width="920" height="576" }
_Figure 5a. Read upward from the leaves. A takes part in just one merge, while C and D each take part in three. Those counts give the codeword lengths._

That’s the basic procedure of [Huffman coding](https://web.stanford.edu/class/ee376a/files/lecture_6.pdf). Among binary prefix codes that always give a particular symbol the same codeword, it finds a tree with the shortest average length. Why should the two least frequent symbols be the first to merge?

If a node has only one child, we can shorten the path by skipping that node. When every symbol has positive probability, an optimal tree has no reason to keep such a node. Now pick a leaf at the greatest depth. Its sibling must also be a leaf. Any children of that sibling would lie deeper than the leaf we picked.

Suppose a frequent symbol sits deeper in the tree than a rare one. Swap them. If their probabilities differ by $p-q>0$ and their depths by $d>0$, we save $pd$ bits on average on the frequent symbol and spend an extra $qd$ bits on the rare one. The average falls by $(p-q)d$, so the original tree couldn’t have been optimal. Swapping equal probabilities or equal depths costs nothing. We can therefore find an optimal tree with the two rarest symbols in the deepest pair of sibling positions.

Merging those two leaves into one of probability $p+q$ shortens the average by $p+q$. If we could improve the smaller tree, we could split that leaf again and keep the same saving. The smaller problem must therefore have an optimal solution in that tree as well. We can repeat this argument until only two symbols remain.

</details>

## 2. How much news is in a digit?

The eight reports took an average of $14/8=1.75$ bits each. We could have worked out that number before drawing the tree. Start with the news that a train has been cancelled.

### 2.1 A question that halves the possibilities

The first question is “Is the train on time?” The chance of a yes is $1/2$. If we hear that it’s not on time, our next question is “Is it delayed?” B originally had probability $1/4$, but we’ve ruled out A. B’s share of what remains is

$$
P(B\mid \text{not A})=\frac{1/4}{1/2}=\frac12
$$

If we reach the third question, C and D are equally likely too. The four symbols started out with unequal probabilities, yet every question we actually answer on the tree is a fifty-fifty choice.

![Eight equal probability units narrow to four, then two and finally the single unit for D.](/assets/img/posts/2026-12-14-compression/fig-21.svg){: width="920" height="478" }
_Figure 6. Each square represents a probability of one eighth. Ruling out A, then B, then C halves the remaining probability at each step._

We expect a cancellation, D, about one time in eight. To reach it, we chose half the interval, then half of that, then half again. A logarithm lets us read $1/8=2^{-3}$ backwards to recover **how many times we halved the interval**. For an outcome of probability $p$, we can write

$$
\begin{aligned}
p&=2^{-I},\\
I&=\log_2\frac1p=-\log_2p
\end{aligned}
$$

We call this quantity the **self-information** or **surprisal** of that outcome. Using base 2 gives us bits as the unit. A certainty carries $-\log_2 1=0$ bits. Each time we halve the probability of a piece of news, we add 1 bit to the information it carries when it arrives.

To put a number on a rare event we have to say **whose information we are conditioning on**. A dispatcher with the maintenance schedule might already be certain the train is cancelled. The board has only the usual service statistics. Our three bits describe what the board learns under those conditions. Even two boards with the same records might make different forecasts. The probabilities we choose to use will determine the code lengths we assign.

First we hear that the train isn’t on time. Then we hear that it isn’t delayed either. That leaves C and D. We’d be in exactly the same position if someone had simply told us, “There’s been a platform change or a cancellation.”

The first report had probability $1/2$. Given what we heard in that report, the conditional probability of the second was also $1/2$. Multiply them and the two reports together had probability $1/4$. In bits we got $1+1$ separately or 2 together.

We multiplied two probabilities and added two bit costs. A logarithm turns the first operation into the second. That will save us from trying to guess the probability of a whole announcement in one go. We can read along, adding up what each new symbol costs given the ones we already have.

<details markdown="1">
<summary>What if the two events depend on each other? Why must the formula be a logarithm?</summary>

Write $E,F$ for two events. Let $P(F\mid E)$ be the probability of $F$ once we know $E$ has happened.

$$
\begin{aligned}
P(E,F)&=P(E)P(F\mid E),\\
I(E,F)&=I(E)+I(F\mid E).
\end{aligned}
$$

Here $I(F\mid E)$ measures the information in learning that $F$ occurred once we know $E$. The events needn’t be independent. The conditional probability already accounts for how much the first report helped us predict the second.

![Halving the probability from one to one eighth in three steps raises the information from zero to three bits.](/assets/img/posts/2026-12-14-compression/fig-d03.svg){: width="920" height="532" }
_Figure 6a. No whole number of halvings gives a probability of one third. The corresponding point on the curve falls between one and two bits, at about 1.585 bits._

Probabilities multiply while transmitted bits add. A logarithm makes those two rules fit together. In fact, three simple requirements leave us no other choice. A less probable outcome must carry at least as much information as a more probable one. For independent outcomes we want $I(pq)=I(p)+I(q)$. And we set the unit by asking for $I(1/2)=1$.

If an outcome of probability $p$ occurs $n$ independent times, its information adds up to $nI(p)$. Bracket $p^n$ between consecutive powers of two by choosing an integer $k$ such that

$$
2^{-(k+1)}<p^n\le 2^{-k}.
$$

Since a smaller probability carries at least as much information, we have

$$
k\le nI(p)\le k+1
$$

Applying $-\log_2$ to the first inequality puts $-n\log_2p$ between the same two integers. Divide both quantities by $n$. The difference between $I(p)$ and $-\log_2p$ is at most $1/n$. We can take $n$ as large as we please, so the two values must agree. For $p=1/3$ we get about 1.585 bits.

</details>

### 2.2 One report and a day’s average

Let $X$ be the random variable that records a train’s status, $x$ one of the symbols we can receive, and $P(x)$ its probability. Until the signal comes in, we don’t know how much news to expect. An on-time train brings 1 bit, a delay brings 2 bits, and either of the other two reports brings 3 bits. Weight each by how often it occurs and take the average.

$$
\begin{aligned}
H(P)&=\sum_x P(x)I(x)\\
&=-\sum_x P(x)\log_2P(x)\\
&=\tfrac12(1)+\tfrac14(2)\\
&\quad+\tfrac18(3)+\tfrac18(3)\\
&=1.75\ \text{bit}.
\end{aligned}
$$

This is **Shannon entropy**. The news that a particular train has been cancelled carries 3 bits. On average, learning the status of a train gives us 1.75 bits. An impossible symbol contributes nothing to that average. As $p$ approaches 0, $-p\log_2p$ approaches 0, so we define the term to be 0 there.

![Each rectangle is as wide as its probability and as tall as its information in bits. The areas sum to 1.75 bits.](/assets/img/posts/2026-12-14-compression/fig-22.svg){: width="920" height="576" }
_Figure 7. B occurs half as often as A but carries twice the information each time. The rectangles have equal areas, so each contributes 0.5 bits to the mean._

Keep the same four possible reports but let every train run on time. The receiver already knows what every signal will say, so the entropy is 0. At the other extreme, if all four reports are equally common, we have no reason to favour one prediction over another. The entropy is 2 bits. Our original fixed-length code earns its keep here. A single startling piece of news can carry far more than 2 bits, yet with four outcomes the **average** can never exceed 2 bits.

We’ve met 1.75 twice. First we counted 14 digits on paper and divided by eight. This time we worked it out from probabilities alone. They agreed for two reasons. The frequencies in our small sample happened to match the probabilities, and each leaf in our tree took up exactly its share of the space. Tomorrow’s eight reports could easily have a different average.

Suppose we record only whether a platform changed. Each train changes independently with probability 1%. “No change”, the report we hear 99% of the time, carries about 0.0145 bits. The occasional “changed” carries about 6.64 bits. Averaging those two numbers with equal weights would be a serious mistake. We hear the first report 99 times as often as the second.

![Binary entropy reaches one bit at even odds. At a 1% chance of a platform change, it falls to about 0.0808 bits per train.](/assets/img/posts/2026-12-14-compression/fig-rare.svg){: width="920" height="688" }
_Figure 8. The curve weights each outcome by its probability. A change conveys about 6.64 bits at the marked point, but only one train in a hundred changes platforms on average._

Per hundred trains we expect about 1.44 bits from the 99 confirmations and 6.64 from the one change. That gives 8.08 bits in all, or about 0.081 per train. **A change can carry a lot of information even when the average information per report is tiny.** Our last code used at least one whole digit for every report. How can we take advantage of an average below that minimum?

### 2.3 How can a report take less than a bit?

We can keep sending whole digits and change what a codeword names. Instead of giving each departure a codeword, give one to the entire day. To make the possible days easy to count, change one condition. Of the day’s 100 departures, **exactly one** will switch platforms. Each train has the same chance of being that one. The previous line could have a day with no changes or a day with several. This one cannot.

Write 1 beside the affected departure and 0 beside every other one and we need 100 bits. Instead, send the number of the row containing the 1. Seven digits will cover rows 0 through 99. Six bits distinguish 64 possibilities and seven distinguish 128. When the office sends `0100101`, the board puts a 1 in row 37 and fills the other 99 rows with zeros.

![Out of 100 departures only number 37 changes platforms. Its seven-bit index is 0100101.](/assets/img/posts/2026-12-14-compression/fig-23.svg){: width="920" height="506" }
_Figure 9. Count from zero at the top left, ten departures to a row. Knowing there is exactly one change, the receiver can reconstruct the full grid from the seven digits on the right._

That’s seven whole bits for the day, or **0.07 bits per departure**. Both ends know that exactly one train changes platforms. If two could change, identifying one train would tell the board nothing about which other train to mark.

Both lines give any particular departure a 1% chance of changing. On this line, though, there are only 100 possible day-long records. Their entropy is $\log_2 100\approx 6.64$ bits per day. Our seven digits are a little longer than that. We could get below the earlier 8.08 bits because the promise of exactly one change reduced the number of timetables we had to distinguish.

<details markdown="1">
<summary>Can grouping reports help even when the departures are independent?</summary>

Consider a small station with just three equally likely reports. A train runs on time, runs late or is cancelled. The entropy is $\log_2 3$. Coding one train at a time with `0`, `10` and `11` costs $5/3$ bits on average. We can’t give any of those three symbols a name 1.585 digits long.

Now group the reports for ten trains. There are $3^{10}=59{,}049$ possible blocks. List them in dictionary order, number them from 0 to 59,048 and transmit a single number.

$$
2^{15}<59{,}049<2^{16}.
$$

With 16 bits we can distinguish every block. We’ve sent ten reports at once, so we’ve spent 1.6 bits per train. A block of 100 takes $\lceil100\log_2 3\rceil=159$ bits, or 1.59 per train. The ceiling $\lceil z\rceil$ is the smallest integer at least as large as $z$. Round up just once per block and all the symbols share the cost of rounding.

![The average lengths per report are 1.667, 1.600 and 1.590 bits for blocks of one, ten and a hundred.](/assets/img/posts/2026-12-14-compression/fig-d04.svg){: width="920" height="518" }
_Figure 9a. The bars in the middle column show only the excess above entropy. Sending ten reports in sixteen bits adds about 0.015 bits per report._

</details>

### Can one more train make the average go up?

Take three equally likely outcomes per train, independent from one departure to the next. This time **every block of the same size gets the same number of bits**. For $n$ trains there are $3^n$ possible blocks. A $b$-bit label can distinguish $2^b$ blocks. We need the smallest integer $b$ for which $2^b\ge 3^n$.

{% include interactive/article-lab.html id="compression-block" %}

Try five trains, then six. There are 243 possible reports for five trains, just under 256, so eight bits suffice. Six trains give 729 reports, too many for nine bits. The average jumps from $8/5=1.6$ to $10/6\approx1.667$ bits. With four outcomes instead, every block fills the available labels exactly. Why?

<details markdown="1">
<summary>What approaches entropy as the block grows?</summary>

For $m$ equally likely outcomes the entropy per train is $\log_2 m$. The block needs $b=\lceil n\log_2 m\rceil$ bits. Rounding up adds less than one bit to the **whole block**, so

$$
0\le b/n-\log_2 m < 1/n.
$$

The upper limit on the excess falls, though the excess itself can jump. If $m=4$, two bits per train always suffice. With three outcomes, a single fixed-length label takes two bits; the shorter average of $5/3$ in Figure 9a uses **variable-length** labels.

</details>

What if the service changes and we keep using yesterday’s probabilities? Will we get the reports wrong or will we just pay a different price?

## 3. Sending today’s news in yesterday’s code

It snowed heavily yesterday. Late trains outnumbered on-time trains two to one. The engineer on duty gave delays the shortest name and went home. Today the skies have cleared and half the trains are back on time. The receiver still has yesterday’s tree, too. What will go wrong on the departure board?

![Yesterday B accounted for half of all departures and A for a quarter. Today the proportions are reversed.](/assets/img/posts/2026-12-14-compression/fig-30.svg){: width="920" height="502" }
_Figure 10. Widths show the probabilities of the four reports. Half of today’s trains run on time, yet the one-bit code still goes to delays._

| Status | Today’s $P$ | Yesterday’s $Q$ | Yesterday’s code |
|:---|---:|---:|:---:|
| A | $1/2$ | $1/4$ | `10` |
| B | $1/4$ | $1/2$ | `0` |
| C | $1/8$ | $1/8$ | `110` |
| D | $1/8$ | $1/8$ | `111` |
{: .compression-table }

In fact, the board gets everything right. When we send `10` for A, the receiver reads `10` as A. The surprise comes when we get the bill. In this morning’s `ABACABAD`, we pay an extra bit for each of the four As and get a bit back for each of the two Bs. Keeping yesterday’s tree cost us 2 bits.

### 3.1 Why cross-entropy needs two probability tables

Yesterday’s table sets the **price**. The price of A is $-\log_2 Q(A)=2$ bits. But **today’s trains** determine how often we pay it. That’s why we multiply by $P(A)$ when we take the average.

$$
\begin{aligned}
H(P,Q)&=-\sum_x P(x)\log_2\! Q(x)\\
&=\tfrac12(2)+\tfrac14(1)\\
&\quad+\tfrac18(3)+\tfrac18(3)\\
&=2\ \text{bit}.
\end{aligned}
$$

This average is the **cross-entropy**. For each symbol we need two numbers. How often does it occur? How much room did we set aside for it in the code? When the two tables agree, $H(P,P)=H(P)$.

![Today’s probabilities P set the widths. Yesterday’s code based on Q sets the heights. The areas add to 2 bits.](/assets/img/posts/2026-12-14-compression/fig-31.svg){: width="920" height="576" }
_Figure 11. A takes up half the width. Yesterday’s code gives it a height of two bits, so A alone contributes one bit to the average per report._

An on-time train takes two bits in yesterday’s code. Half the departures are on time, contributing $0.5\times2=1$ bit to the average. A delay takes one bit and occurs a quarter of the time, contributing 0.25. Add the other two terms and we get two bits. Even in the last step we need to keep **what happens today and what we predicted yesterday** separate.

There’s a useful way to read yesterday’s code backwards. The codeword `10` occupies a quarter of the tree because two digits halve the available width twice. If a model reserves a fraction $q$ of the space for a symbol, the ideal length of its address is therefore $-\log_2 q$. We can calculate that number before we have an actual code.

Try switching between **Swap A/B** and **Uniform** below. Both come to 16 bits, though the symbols that run up the bill are quite different. Now select **Match P** and raise the probability of A to 90%. B, C and D split the remaining 10% in the ratio $2:1:1$.

{% include interactive/article-lab.html id="compression-cost" %}

Whether we set the probability to 50% or 90%, if we have to pick the single most likely symbol, we always pick A. We’re right four times out of eight. At 90%, though, all four As together cost just 0.61 bits, while C and D, each of which occurs only once, cost 5.32 bits apiece. B gets 5% and occurs twice, adding another 8.64 bits. Using the unrounded values gives about 19.90 bits in total. Knowing the most common answer is one skill. Knowing how much room to leave for the rare ones is another.

The 19.90 bits are an **ideal length**, the cost implied by the model’s probabilities. When we send a message we’ll have to settle the bill in whole bits. How much of that bill could we have avoided?

### 3.2 What a bad forecast costs

Go back to the table we made on the snowy day. Expecting too many delays cost us an average of 2 bits per train. The table that matched today’s service cost 1.75. The difference is 0.25 bits per train, or 2 bits for eight trains. Those are the very two bits we counted by swapping the codes for A and B.

The **extra cost we pay on average by using a model $Q$ in place of the true distribution $P$** is the Kullback-Leibler divergence, or **KL divergence**.

$$
H(P,Q)=H(P)+D_{\mathrm{KL}}(P\Vert Q).
$$

On the left is the whole bill. The first term on the right comes from the uncertainty of the service itself. The second is the part a better forecast can reduce. We’ll see exactly this split when we train a language model.

![A matched code takes 1.75 bits per report on average. Yesterday’s code takes 2.](/assets/img/posts/2026-12-14-compression/fig-32.svg){: width="920" height="422" }
_Figure 12. Both bars include the entropy of today’s service. The segment marked KL shows the extra quarter of a bit per train that yesterday’s probabilities cost._

The report survived yesterday’s forecast because **both ends used it**. Suppose only the station office switched to today’s code. It would send `0` for an on-time train and the board would read it as a delay. A poorly chosen shared forecast can waste bits. A disagreement over the codebook can change the message itself.

Had all eight trains happened to run on time today, the model that gave A 90% would have won. But averaged over days generated by $P$, the extra cost can never be negative. Giving one outcome more room leaves less for the others, and having to pick out a tiny interval can be expensive.

Can we swap the two arguments of KL divergence? Imagine a station where every train runs on time. If we use a table that gives equal odds to punctuality and delay, we waste 1 bit on every report. Now take a table that allows only on-time arrivals to a station where half the trains run late. We can’t even report the first delay.

<details markdown="1">
<summary>Why the average excess cost can never be negative</summary>

Suppose $Q$ gives positive probability to every symbol that can occur. Group the two averages by symbol.

$$
\begin{aligned}
&H(P,Q)-H(P)\\
&=\sum_xP(x)\log_2 P(x)\\
&\quad-\sum_xP(x)\log_2 Q(x)\\
&=\sum_xP(x)\log_2\frac{P(x)}{Q(x)}\\
&=D_{\mathrm{KL}}(P\Vert Q).
\end{aligned}
$$

To see why the loss can never be negative, divide the width the model gives each symbol by its true probability. Call this ratio $r_x=Q(x)/P(x)$. If we want to give one symbol twice its share, we have to borrow from the others. The average ratio, weighted by $P$, is at most 1.

$$
\sum_{P(x)>0}P(x)r_x
=\sum_{P(x)>0}Q(x)\le1.
$$

The saving in bits, though, is the **logarithm** of the ratio. Raising the ratio from 1 to 1.5 saves about 0.585 bits, while cutting it from 1 to 0.5 costs a full bit. The difference comes from the downward bend of the logarithm. Draw a line segment between two points on the curve and it lies below the curve. The same holds for a weighted average of several points. Jensen’s inequality gives us

![The two probability ratios average to one. The midpoint of the chord joining the two points is about 0.208 bits below zero.](/assets/img/posts/2026-12-14-compression/fig-d05.svg){: width="920" height="590" }
_Figure 12a. With equal weights, the saving of 0.585 bits on one outcome falls short of the extra bit needed for the other. The average length increases by about 0.208 bits._

$$
\begin{aligned}
-D_{\mathrm{KL}}(P\Vert Q)
&=\mathbb E_P[\log_2 r_X]\\
&\le\log_2\mathbb E_P[r_X]\\
&\le\log_2 1=0.
\end{aligned}
$$

Equality in the first step requires the same ratio for every symbol that can occur. For equality in the second step as well, that common ratio must be 1. The cheapest probability table is therefore $P$ itself. At the other extreme, if a symbol has $P(x)>0$ but we give it $Q(x)=0$, we leave no room at all to send it. The cross-entropy is then infinite.

</details>

### 3.3 How close can we get to the limit?

If we knew the true probabilities, could a cleverer code beat 1.75 bits per train? For independent reports drawn from the same distribution and sent with a binary prefix code, **Shannon entropy is a lower bound on the average length**. Coding reports in blocks can bring the cost per train as close to that bound as we like. That’s the implication of [Shannon’s noiseless coding theorem](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf#page=16) for this station.

![The per-symbol upper bound H + 1/n approaches the entropy H as the block size n grows.](/assets/img/posts/2026-12-14-compression/fig-33.svg){: width="920" height="508" }
_Figure 13. The dashed line bounds the average length per symbol when we round up once per block. For these four probabilities the code already reaches the horizontal line at 1.75 bits per report._

In a binary prefix tree, giving one symbol the code 0 rules out every longer code that starts with 0. Give another symbol the code 1 and there’s nowhere to put a third. Short codes are scarce.

Why code a whole block at once? Suppose the ideal length of a block is 6.3 bits. Rounding up to 7 costs 0.7 extra bits for the **entire block**. Whatever the length, rounding up adds less than one bit. For a block of $n$ symbols, that’s less than $1/n$ extra bits per symbol.

The lower bound concerns **an average over messages drawn under the same conditions**. A receiver who has memorised a particular file might need only a short instruction to retrieve it. To compare that result with sending an unfamiliar document, we would first have to agree on what is already available to the receiver.

<details markdown="1">
<summary>Why every prefix code obeys the bound and how block codes approach it</summary>

Let $U$ give equal probability to all four symbols. Then $H(P,U)=2$ whatever the trains do. Our result above tells us that $H(P)\le 2$. For $m$ possible outcomes the same calculation gives $H(P)\le\log_2m$.

Let’s go a step further. Someone turns up with an ingenious prefix code and insists that probability never entered their head when they designed it. Does entropy still set a limit on what their code can do?

There’s a constraint on giving symbols names of different lengths. Place an interval of width 1 at the root of a binary tree. Give half to the left child and half to the right, repeating at each fork. A leaf at depth $\ell$ occupies a width of $2^{-\ell}$. No leaf can sit below another leaf, so their intervals don’t overlap. If the codeword for symbol $x$ has length $\ell(x)$, it follows that

$$
K=\sum_x2^{-\ell(x)}\le1.
$$

This is the **Kraft inequality**. As soon as we assign a one-bit name to the on-time signal, we’ve used up half the space available for all our names. Suppose we’d like lengths 1, 2, 2 and 3 for the four symbols. Since $1/2+1/4+1/4+1/8$ already exceeds 1, no arrangement of branches can do the job.

![There are eight slots at depth three. Lengths 1, 2, 3, 3 fit exactly, but lengths 1, 2, 2, 3 need nine.](/assets/img/posts/2026-12-14-compression/fig-d06.svg){: width="920" height="526" }
_Figure 13a. Shortening C by a bit doubles its share of the tree from one slot to two. That pushes D beyond the dashed boundary._

Conversely, if the lengths satisfy the inequality, we can place the codewords on free branches, shortest first. At depth 3, a one-bit leaf claims four of the eight slots and a two-bit leaf claims two. At the depth where we want to place the next leaf, all earlier choices occupy whole numbers of slots. If the remaining width is at least the width of one such leaf, at least one slot must be free.

All we need from the tree is the depth $\ell(x)$ of each symbol. The widths of the leaves add up to the $K$ we found earlier. Take just the space in use and scale the widths up to a total of 1. We now have the probability table $R$ implicit in the code.

$$
R(x)=\frac{2^{-\ell(x)}}{K}.
$$

Taking logarithms on both sides and solving for the length gives $\ell(x)=-\log_2R(x)-\log_2 K$. The average length $L$ then splits into three terms.

$$
\begin{aligned}
L&=H(P,R)-\log_2 K\\
&=H(P)+D_{\mathrm{KL}}(P\Vert R)\\
&\quad-\log_2 K.
\end{aligned}
$$

The first term measures the uncertainty in the news itself. The second is the cost of giving the branches the wrong shares of the available space. The third is the cost of leaving part of the tree empty. We’ve just proved that the second term is nonnegative, and $K\le1$ makes the third nonnegative too. No binary prefix code can beat $H(P)$ on average.

How close can we get? Round each length up to $\lceil-\log_2 P(x)\rceil$. Each leaf now occupies at most $P(x)$ of the space, so the lengths satisfy the Kraft inequality. Rounding up costs less than 1 bit each time. Now take a block of $n$ symbols drawn independently from the same distribution. Their probabilities multiply and their information adds up. If $L_n$ is the average length of the code for a block, this construction gives us

$$
H(P)\le \frac{L_n}{n}< H(P)+\frac1n
$$

for the average length per symbol. The upper bound on the rounding cost falls as $1/n$, just as in the block experiment. Here the labels within a block size need not all have the same length.

</details>

### 3.4 When the wire sounds like a coin toss
{: id="34-compressed-bits" }

Imagine listening in on the wire to the departure board. We have been trying to predict whether the next train will leave on time. Now try predicting **the next bit on the wire**. The reports keep coming, and we still assume that each train’s status is independent of all the others.

With yesterday’s code, there’s a good moment to make a bet. Wait until the board finishes reading one report. Then bet on `1` for the first bit of the next one. Only B, a delay, starts with `0`. Today just one train in four runs late. On those first bits alone we can expect to be right 75% of the time.

Now both ends switch to today’s code. A, an on-time departure, gets `0`. The other three reports all begin with `1`. Half the trains leave on time, so our advantage vanishes at the first bit.

Suppose we hear `1`. With A out of the running, can we do better on the second bit? Half the remaining trains are delayed. The other half have either changed platforms or been cancelled. B requires a `0` next, C and D a `1`. Again it’s an even bet. If we hear `11`, we’re down to C and D, which are equally rare.

![Yesterday’s code starts with 1 three quarters of the time. Today’s code gives a 50-50 split at the start, after 1 and after 11.](/assets/img/posts/2026-12-14-compression/fig-fair-forks.svg){: width="920" height="656" }
_Figure 14. Each bar represents all the trains still possible given the bits we have read so far. The left side gives the chance of a 0 next, the right side the chance of a 1. ACD means A, C or D. Each row conditions on the remaining possibilities._

At the end of a codeword we start afresh. Since the next train is independent of the last, nothing in the entire history of the wire gives us better than even odds on the next bit. In cutting the average from 2 to 1.75 bits per train we’ve used up the very regularity that let us win our bet.

What does it mean for the bits to behave like **independent tosses of a fair coin**? The cover example, `01001100100111`, happens to contain seven zeros and seven ones. So does `01010101010101`. If the second string was made by alternating the digits, however, the first bit tells us all the rest. What matters is whether knowing the past improves our prediction of the next bit.

We might hear eight zeros in a row when the wire goes live. All it takes is eight consecutive on-time departures, with probability $(1/2)^8=1/256$. The first eight bits on the cover, `01001100`, break down as `0 | 10 | 0 | 110 | 0`. That spells `ABACA`. The sequence contains three As, one B and one C. Multiplying their probabilities gives $(1/2)^3 \times (1/4) \times (1/8)=1/256$.

![The first eight bits could give eight on-time departures or the five reports ABACA. Each of these two strings has probability 1/256.](/assets/img/posts/2026-12-14-compression/fig-fair-prefixes.svg){: width="920" height="548" }
_Figure 15. We read eight bits in each row and recover different numbers of reports. Each bracket spans one train’s codeword. The gaps are there to show the boundaries._

What if the eighth bit **cuts through a codeword**? Seven zeros followed by a one tell us that seven trains left on time and the eighth did not. The final one still allows B, C or D. Their probabilities sum to $1/2$, so this prefix also has probability $(1/2)^7 \times (1/2)=1/256$.

Write down any string of $n$ bits in advance. The probability that the stream starts with that string is $2^{-n}$. In this precise sense the wire carries what sounds like **random noise**. Even given the entire past, the next digit has an entropy of one bit, the most a binary digit can convey on average. If we could systematically improve our predictions of the next bit using the preceding ones, we could use those probabilities to compress a long stream further on average.

What happened to the information in the reports? Eight independent reports contain $8 \times 1.75=14$ bits of information on average. The board recovers all eight reports under either code. **Packing the same information into 14 digits on average instead of 16 increased the information per digit.**

Unplug the wire and feed the board fair coin tosses instead. It will display a plausible service, with half the trains on time and a quarter delayed in the long run. That timetable tells me nothing about whether my train will leave on time today. The board already knows the codebook. **It takes the bits from the station office to tell it what actually happened.**

Even a Huffman code with the shortest possible average length need not give us even odds at every fork. Our exact result depends on a fortunate fit. The reports are independent and their probabilities, $1/2$, $1/4$, $1/8$ and $1/8$, fit a tree of successive halvings perfectly. In [Klein and Shapira’s tests on real data](https://doi.org/10.3390/info11040196), the patterns that survived compression depended on the coding method.

Suppose the chance of an on-time departure is 40%. The first fork no longer fits. We can still get close to entropy on average by coding many reports together. But a codebook listing every possible sequence of 100 four-way reports would take $4^{100}$ rows. We need to send just one of those rows today. Can we find its address without writing down the others?

## 4. An address for a whole message

### 4.1 Narrowing the interval one symbol at a time

In Figure 5, A occupied the left half of the interval. Switch to a line where it deserves 40%. A single fork of our binary tree can only split things in half. On a ruler we can simply make a mark at 0.4. Give B, C and D the next 30%, 20% and 10%. The message is `ABAC`, and both sides know to expect four symbols.

Lay out a ruler from 0 to 1. Give A the leftmost 40%, then place B, C and D beside it in order. The first symbol is A, so we keep just $[0,0.4)$. Including the left endpoint and excluding the right gives every point on a boundary exactly one owner.

Treat the entire remaining interval as a fresh ruler. B starts at the 40% mark and runs to the 70% mark. On the original scale that’s from $0.4\times0.4=0.16$ to $0.4\times0.7=0.28$.

| Symbols read | Left endpoint | Right endpoint | Width |
|:---|---:|---:|---:|
| `A` | 0 | 0.4 | 0.4 |
| `AB` | 0.16 | 0.28 | 0.12 |
| `ABA` | 0.16 | 0.208 | 0.048 |
| `ABAC` | 0.1936 | 0.2032 | 0.0096 |
{: .compression-table }

Let’s check the left endpoint in the last row. A and B come before C, so we move across 70% of the current width. Remember that we’re already starting at 0.16. That puts us at $0.16+0.048\times0.7=0.1936$. From here C takes up 20% of the width, or 0.0096.

![The width left after each letter of ABAC is 0.4, 0.12, 0.048 and finally 0.0096.](/assets/img/posts/2026-12-14-compression/fig-41.svg){: width="920" height="604" }
_Figure 16. Each dark cell expands to fill the next ruler. The proportions stay the same, but the width W on the original scale falls to 0.0096 after four letters._

Now imagine receiving the number **0.2**. On the first ruler it falls inside A. Zoom in on A and it falls inside B. Zoom in again and it falls inside A, then finally inside C. The sender narrowed the interval and picked a number. The receiver retraced the same path by checking which interval held that number at each step. This is **arithmetic coding**.

The same point, 0.2, picks out different letters at different steps. As we locate `ABAC` among the four-letter messages, the letters already recovered determine the **origin and unit of the next scale**. If the current interval is $[a,b)$ and we received the point $z$, its relative position is $(z-a)/(b-a)$. With that coordinate we can start each step on a ruler running from zero to one.

![The local positions 0.2, 0.5, 1/3 and 5/6 select A, B, A and C in turn.](/assets/img/posts/2026-12-14-compression/fig-walk.svg){: width="920" height="664" }
_Figure 17. The point 0.2 lies halfway through A. Expanding A to the full ruler puts the same point at 0.5, inside B. Two more changes of scale recover A and C._

After reading A, our position is $0.2/0.4=0.5$. This lies in B, between 0.4 and 0.7. Within B the position is $(0.5-0.4)/0.3=1/3$. That’s in the leftmost 40%, another A. Within that A we are at $(1/3)/0.4=5/6$. This lies between 0.7 and 0.9, so the last letter is C. Repeating the sender’s subdivisions has recovered every letter.

### 4.2 How many bits will it take to send 0.2?

In binary, 0.2 goes on forever as $0.001100110011\ldots_2$. Fortunately, the receiver can make do with any number from 0.1936 up to, but excluding, 0.2032.

The first digit after the binary point chooses a half of the ruler, 0 for the left and 1 for the right. With `00` we choose the left half of the left half. Six digits pick one of 64 equal cells. Seven pick one of 128.

We want the four symbols to stay the same whatever bits follow the ones we send. That means **one entire cell** has to fit within the interval for `ABAC`.

![Six-bit and seven-bit grids aligned with the same interval for ABAC. Only the finer grid fits a whole cell inside it.](/assets/img/posts/2026-12-14-compression/fig-01b-binary-grid.svg){: width="920" height="740" }
_Figure 18. The vertical band belongs to `ABAC`. The second cell from the left on the lower grid ends at 0.203125, just inside the edge of the band at 0.2032._

With 6 bits, each cell has width $1/64=0.015625$. That’s wider than the 0.0096 we have to fit it into. What if we try 7 bits and take the cell starting 25 divisions from zero?

$$
\begin{aligned}
\frac{25}{128}&=0.1953125,\\
\frac{26}{128}&=0.203125.
\end{aligned}
$$

Both endpoints fit. Write 25 in seven binary digits and we have our answer, **`0011001`**.

{% include interactive/article-lab.html id="compression-interval" %}

Finish encoding `ABAC`, then switch to **Decode** and advance one step at a time. The decoder uses the midpoint of the cell we just chose, $51/256=0.19921875$. Once we’ve identified the first A, the point’s relative position within A is $0.19921875/0.4\approx0.498$. That’s between 40% and 70% of the way along the new ruler, so the next symbol is B. The receiver got neither the original message nor a list of the intervals the sender visited.

Next, compare `AAAA` and `DDDD`. The first interval hugs 0 and the second hugs 1. You can tell how much narrower the second interval is by comparing the number of bits the two messages take.

Four As leave a width of $0.4^4=0.0256$. Since it starts at zero, a cell of width $1/32$ is too big but $1/64$ fits. We send six zeros. Four Ds leave an interval of width $0.1^4=0.0001$ at the far right. Even $1/8192$ is too wide, but $1/16384$ fits. We need fourteen ones.

![AAAA has width 0.0256 and takes six zeros. DDDD has width 0.0001 and takes fourteen ones.](/assets/img/posts/2026-12-14-compression/fig-runs.svg){: width="920" height="488" }
_Figure 19. These intervals touch the left and right ends of the ruler respectively. The interval for DDDD is 1/256 as wide, so its grid spacing must be halved eight more times before a cell fits._

That’s eight more digits for a message with the same number of letters. Divide the widths and we get $0.0256/0.0001=256=2^8$. A **ratio** of probabilities tells us about a **difference** in lengths.

<details markdown="1">
<summary>Could we send just six digits and fill the rest with zeros?</summary>

Yes, with a different agreement. If we mark the end and fill the remaining positions with zeros, `001101` stands for exactly $13/64=0.203125$. That **point** is inside the interval for `ABAC`. Let any bits follow `001101`, however, and we have to allow for the entire right-hand cell on the top row of Figure 18. It extends beyond the band.

![The prefix 001101 with zero padding falls inside the interval for ABAC. Appending a one and then zeros places the point outside.](/assets/img/posts/2026-12-14-compression/fig-d07.svg){: width="920" height="504" }
_Figure 19a. The seventh bit can move the point past 0.2032. The six bits identify the point on the left only if the decoder knows where to stop and fills the rest with zeros._

More generally, if the first $b$ bits spell the integer $k$ and all subsequent bits are free, the corresponding binary fractions occupy this interval.

$$
\left[\frac{k}{2^b},\frac{k+1}{2^b}\right).
$$

</details>

### 4.3 Where the fractions of a bit go

Each time we read a symbol, we multiply the remaining width by its probability. The final width $W$ is exactly the probability the model assigned to the whole message.

$$
\begin{aligned}
W&=0.4\cdot0.3\cdot0.4\cdot0.2\\
&=0.0096,\\
-\log_2 W&\approx6.703\ \text{bit}.
\end{aligned}
$$

The probabilities give a cost of 6.703 bits. The cell’s address takes seven bits. We went through four choices without rounding up once. We picked a cell only at the end.

Now select **AABC** in the [interval experiment](#lab-compression-interval). The letters have changed order, but their probabilities still multiply to 0.0096. Should seven bits still suffice?

- `ABAC` leaves $[0.1936,0.2032)$. The cell from $25/128$ to $26/128$ fits.
- `AABC` leaves $[0.0976,0.1072)$. The grid line $13/128$ cuts it in two. Neither side contains a whole seven-bit cell. The eight-bit cell starting at $25/256$ fits, giving `00011001`.

**Width determines the ideal length. Position matters for the whole cell.** In Section 3 we could arrange the prefix codewords ourselves, paying less than one extra bit per block. Here we have already placed each message on the ruler. To get a cell fully inside its interval, we may need one more bit. That is where the two-bit bound below comes from.

In our first experiment we priced A at $-\log_2 0.9\approx0.152$ bits when we gave it a 90% probability. To send one A we keep 90% of the ruler. Even after ten As in a row we still have $0.9^{10}\approx0.349$ left. The whole cell $[0,1/4)$ represented by `00` fits inside it, so those two bits carry all ten symbols. We settle up for the fractional bits just once, at the end.

![After ten As, 34.9 percent of the original interval remains. The first quarter marked 00 lies inside it.](/assets/img/posts/2026-12-14-compression/fig-43.svg){: width="920" height="588" }
_Figure 20. Each A keeps 90% of the preceding interval. If both sides know the count is ten, the two bits selecting the first quarter suffice for the whole run._

We’ve assumed both ends know how many symbols to expect. A real file needs to carry a length or an explicit end symbol.

<details markdown="1">
<summary>Why choosing a whole cell costs less than two extra bits</summary>

Let $b$ be the number of bits in the address and $W$ the final interval width.

For a grid cell to fit, we need $2^{-b}\le W$. Conversely, shrink the cells to a width of $W/2$ or less. Even if we use up almost a whole cell getting from the left endpoint to the first grid mark, the next cell fits in its entirety. So the shortest possible length $b$ satisfies

![Halving the grid spacing puts a whole cell inside the interval of fixed width W.](/assets/img/posts/2026-12-14-compression/fig-d08.svg){: width="920" height="484" }
_Figure 20a. The upper band overlaps two cells without containing either. At a spacing of W/2 or less, even losing almost a whole cell at the left edge leaves space for the next one._

$$
\begin{aligned}
-\log_2 W&\le b\\
&\le\lceil-\log_2 W\rceil+1\\
&<-\log_2 W+2.
\end{aligned}
$$

Try squeezing a long novel into a single floating-point number between 0 and 1 and the two endpoints will soon round to the same value. [Witten, Neal and Cleary’s implementation](https://web.stanford.edu/class/ee398a/handouts/papers/WittenACM87ArithmCoding.pdf) uses an integer range. Whenever the endpoints agree on the leading bit, the encoder sends that bit and expands the remaining range. If the interval straddles the middle boundary and a bit is still in doubt, the encoder deals with it later.

</details>

When the receiver gets to B in `ABAC`, it already knows the first symbol was A. If B often follows A, why not give B a wider interval on the second ruler?

## 5. How the past changes the price of the next symbol

### 5.1 Same counts, different timetables

The stationmaster hands us the logs for two more lines. Each has eight As and eight Bs. On which line would you rather bet on the status of the next train?

```text
ABABABABABABABAB
AABBAABBAABBAABB
```

If you looked at the frequency table and said 1 bit for each line, you’ve answered one question exactly. **Pick a position at random. How uncertain are you about the symbol there?** Now suppose I tell you that the last train on the first line was an A.

![Adjacent pairs in the two train logs. Only AB and BA occur in the first log. All four pairs occur in the second.](/assets/img/posts/2026-12-14-compression/fig-02-context.svg){: width="920" height="720" }
_Figure 21. Count the 15 adjacent pairs from left to right, stopping at the last symbol. We don’t join the ends. The two lines have identical letter counts, yet the previous letter tells us much more on one line than on the other._

On the first line, all eight As were followed by B. All seven Bs that had a successor were followed by A. If both ends already know that the trains alternate, we only have to send the first letter. On the second line, A was followed by A four times and by B four times. After B the split was nearly as even, three to four. For someone who can see just one letter back, the next train is almost a coin toss.

Is the second line really that much more erratic? Look one place further to the left. After `AA` comes B, and after `AB` comes B too. After `BB` comes A, and after `BA` comes A too. **Flip the symbol two places back** and you have the next one. If we know the rule, the first two letters are enough to get us going. Of course, if we only discovered the rule by studying these sixteen letters, we still have to teach it to the receiver.

![The odd and even positions in AABBAABB each alternate between A and B.](/assets/img/posts/2026-12-14-compression/fig-lag.svg){: width="920" height="456" }
_Figure 22. Each arrow skips one letter and flips the one two places back. If both sides know the rule, the first two letters determine the rest._

Let’s put a price on that difference. On another line the reports tend to alternate, with occasional exceptions. Give the first train even odds, then give a 90% chance to whichever status we didn’t just see. After A we widen B’s interval to 90%. After B we widen A’s. Both ends know the rule.

| Log | Widths chosen | Product | Cost (bits) |
|:---|:---|---:|---:|
| `ABA` | 0.5 × 0.9 × 0.9 | 0.405 | 1.304 |
| `ABB` | 0.5 × 0.9 × 0.1 | 0.045 | 4.474 |
{: .compression-table }

With even odds throughout, both records would cost three bits. Now the third train makes a difference. Each cost is the negative logarithm of the final width. The prediction fails in `ABB`, yet 10% of the interval is still available for the exception. After reading the first two symbols the receiver sets aside exactly the same 10% for B. That’s how we’ll leave room for platform 9.

![Splitting the 0.45 probability of AB in a ratio of nine to one gives 0.405 for ABA and 0.045 for ABB.](/assets/img/posts/2026-12-14-compression/fig-branch.svg){: width="920" height="516" }
_Figure 23. The 90% and 10% shares apply within AB. Multiply each share by 0.45 to recover the width of its interval on the original ruler._

Try the two logs again, but let each rule be wrong occasionally. Both ends know the same three alternatives in advance. The first assigns equal odds at every step. The second bets 90% on the opposite of the previous letter. The third bets 90% on the opposite of the letter **two places back**. Until the required letter exists, the odds are even. Each curve assumes that both ends have already agreed on that rule; no rule is fitted to the log.

{% include interactive/article-lab.html id="compression-context" %}

In `AABB`, the third letter is B. Both references are A, so both bets succeed. At the fourth letter the references disagree. The previous B suggests A, but the A two places back suggests B. Compare the costs of this one decision: $-\log_2 0.1\approx3.32$ versus $-\log_2 0.9\approx0.15$ bits. Flip one letter in the middle of a longer log. It changes the current bill and becomes evidence for a later prediction. More history only helps if the rule uses the right clue.

### 5.2 What is a clue worth?

Suppose one coin toss chooses the first symbol and then the service alternates forever. Pick a position in advance and A and B are equally likely. Yet a million symbols take just the one bit that identifies the first. Charging a bit at every position would count the outcome of the same coin toss a million times.

The average uncertainty left once we know the past is the **conditional entropy**. The reduction in uncertainty, on average, is the **mutual information** between the past and the next symbol. In a perfectly alternating service, the last symbol tells us a full bit. If the next train is independent of the previous one, knowing the last symbol saves nothing.

![With no context either symbol is equally likely. In the alternating sequence an A guarantees a B next.](/assets/img/posts/2026-12-14-compression/fig-52.svg){: width="920" height="508" }
_Figure 24. A fair toss chooses the first letter and the sequence then alternates. Any fixed position has one bit of uncertainty, all of which disappears when we learn the preceding letter._

Remember the line in Section 2 with exactly one platform change a day? The first departure has a 1% chance of a change. If the first 99 trains have all left from their usual platforms, the probability for the last train is 100%. If the change has already happened, it’s 0%. Either way, by the last departure the earlier reports have told us everything we need to know.

Now imagine the station office sending those reports one by one. By the time it encodes the second report, the board has already decoded the first. Both know whether the platform change is still to come. **They can use that shared history to predict the next report without sending the history again.** Each step adds only the uncertainty that remains.

Longer contexts also create more cases to remember. Even with just A and B, a table indexed by the ten preceding letters needs $2^{10}=1{,}024$ rows. Even if 300 observations gave us 300 distinct histories, at least 724 rows would still be empty. An approach that writes down every possible history and counts its occurrences runs into trouble especially quickly with sentences.

![Among 1,024 possible ten-letter histories of A and B, 300 observations cover at most 300 cells.](/assets/img/posts/2026-12-14-compression/fig-sparse.svg){: width="920" height="528" }
_Figure 25. Each square stands for one history. Even 300 distinct observations leave 724 squares empty. Repeated histories leave more gaps._

<details markdown="1">
<summary>Working out the value of one preceding symbol in the second row of Figure 21</summary>

Call the previous letter $X$ and the next one $Y$. Make one little frequency table for the cases where $X$ is A and another for the cases where it’s B. Work out how much uncertainty remains in each table, then take an average weighted by how often we get to use each one. The result is the **conditional entropy**.

$$
\begin{aligned}
&H(Y\mid X)\\
&=\sum_x P(x)H(Y\mid X=x).
\end{aligned}
$$

Pick one of the 15 pairs on the second line of Figure 21, giving each pair the same chance. With probability $8/15$ the first letter is A, leaving us with 1 bit of uncertainty. With probability $7/15$ it’s B, after which A and B have probabilities $3/7,4/7$. For two outcomes with probabilities $p$ and $1-p$, let the entropy be $h_2(p)$. Our weighted average comes to

$$
\begin{aligned}
H(Y\mid X)
&=\tfrac8{15}\cdot1+\tfrac7{15}h_2(3/7)\\
&\approx0.993\ \text{bit}.
\end{aligned}
$$

Count just the second letters of those same 15 pairs and you’ll find seven As and eight Bs. That gives $H(Y)=h_2(7/15)\approx0.997$ bits. Knowing the first letter saves us about 0.004 bits on average. That saving is called the **mutual information** between the two letters.

![The next-letter counts are seven As and eight Bs overall, four and four after A, and three and four after B.](/assets/img/posts/2026-12-14-compression/fig-d09.svg){: width="920" height="496" }
_Figure 25a. Splitting the 15 pairs by the first letter barely changes the proportions. Weighting the bottom two entropies by eight and seven pairs gives a saving of about 0.004 bits over the top row._

$$
\begin{aligned}
&I(X;Y)=H(Y)-H(Y\mid X)\\
&=\sum_x P(x)\,D_{\mathrm{KL}}\!\left(
P_{Y\mid x}\Vert P_Y\right).
\end{aligned}
$$

Expand both entropies and group terms with the same $x$ to get the second line. Each KL divergence measures how much extra ideal code length we pay, on average in that context, for using the overall table instead. Since KL divergence is nonnegative, knowing the true conditional probabilities cannot increase the **average ideal code length**. That’s not a guarantee about the size of every file. In Section 4 even intervals of equal width could take different numbers of bits to specify.

What if we have to **estimate** the probabilities? Suppose A has appeared three times, always followed by B. Assign zero probability to a second A and there will be no interval for it if the next pair is AA.

</details>

<details markdown="1">
<summary>The chain rule and the entropy rate of a long sequence</summary>

Add up the entropies of the individual positions and you get a million bits. The entire file has an entropy of 1 bit. We’ve counted the outcome of the same coin toss a million times. To count it just once, start with the multiplication rule for probabilities. Let $x_{<t}$ stand for everything we’ve heard up to, but excluding, symbol $t$. Write $x_{1:n}$ for the whole sequence from the first symbol through the $n$th.

$$
\begin{aligned}
P(x_{1:n})
&=\prod_{t=1}^n P(x_t\mid x_{<t}),\\
H(X_{1:n})
&=\sum_{t=1}^n H(X_t\mid X_{<t}).
\end{aligned}
$$

Take the negative logarithm of the first line to get the information in one particular file. Average over the possible files and you get the second line, the **chain rule** for entropy. For our alternating broadcast, the sum on the right is $1+0+0+\cdots$. How much fresh information arrives per symbol on average as the recording gets longer and longer? When the limit exists, we call it the **entropy rate**.

$$
\mathcal H=\lim_{n\to\infty}\frac{H(X_{1:n})}{n}.
$$

The alternating broadcast has an entropy rate of zero. The recording still contains the outcome of that first coin toss. We’re spreading its 1 bit over an ever-growing number of letters.

![Total entropy stays at one bit as the alternating sequence grows. Entropy per letter falls as 1/n.](/assets/img/posts/2026-12-14-compression/fig-d10.svg){: width="920" height="534" }
_Figure 25b. One coin toss determines the whole sequence. At eight letters the total remains one bit, or one eighth of a bit per letter._

</details>

<details markdown="1">
<summary>Could the two ends learn the probabilities as they go?</summary>

The two ends can start with a pair of identical blank notebooks. Imagine a station with just two signals, A and B. We give each signal one tally mark to start with. From then on, we add that one mark to the number of times we’ve actually seen each signal and use the counts to predict the next one.

Write $n_A$ and $n_B$ for the numbers of actual As and Bs we’ve observed.

$$
q(A)=\frac{n_A+1}{n_A+n_B+2}.
$$

For a run of As we give the first A probability $1/2$, the second $2/3$ and the third $3/4$. The probability of the whole run is

$$
\tfrac12\cdot\tfrac23\cdot\tfrac34=\tfrac14.
$$

Keeping the odds at fifty-fifty would have cost 3 bits. Updating the tally brings the ideal length down to 2 bits. If the fourth signal is B, we’ve left it only $1/5$ of the ruler and it costs us about 2.32 bits in one go. Learning something changes the prices we’ll pay for the next few pieces of news.

![Three As raise the forecast for another A from one half to four fifths. The observed fourth letter B has probability one fifth.](/assets/img/posts/2026-12-14-compression/fig-d11.svg){: width="920" height="522" }
_Figure 25c. Only the history on the left determines the widths in the middle. The symbol sent on the right first affects the following row._

The receiver can update the counts as soon as it decodes each signal. If both ends do the same arithmetic, we never have to send the counts. The order matters: **predict, encode and decode the actual symbol, then update**.

Suppose the sender counts the first A *before* encoding it. The sender now assigns A the first $2/3$ of the ruler, but the receiver still gives it only the first $1/2$. Both would read 0.25 as A. At 0.6 the sender means A and the receiver reads B. They can disagree on the very first symbol.

We can use this idea of **prequential coding** with a large model too. Send the first batch of data using a code both sides already know. Both sides train on that batch, use the resulting model to send the next one, then add the newly decoded data to the training set and train again. [Blier and Ollivier](https://arxiv.org/abs/1802.07044) used this approach to study how concisely neural networks can describe data. Two learners might end up equally good at prediction. If one spots a pattern after ten examples and the other needs ten thousand, the bill for sending the examples in between could be very different.

</details>

### 5.3 What does a sentence give away?

Try filling in the blanks.

> Train K742 leaves from platfor□ 8.
>
> Train K742 leaves from platform □.

You can supply the missing `m` even if you’ve never taken a train. To fill in the second blank, it helps to remember what you just heard at the station and whether the two announcements refer to the same train. Those are very different uses of context.

![Familiar spelling and endings suggest m and 다. An earlier notice for K742 points to platform 8.](/assets/img/posts/2026-12-14-compression/fig-53.svg){: width="920" height="484" }
_Figure 26. The missing letters follow familiar patterns in English and Korean. To use the earlier platform number, we also need to match the train._

[In 1951 Shannon](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf) gave readers a stretch of English prose and asked them to guess the next letter. If they missed, they kept trying other letters until they got it right. Just knowing how many guesses it took let Shannon put bounds on the uncertainty. Nobody had to write down a probability for every letter of the alphabet.

Give the 26 letters and the space equal weight and you get $\log_2 27\approx4.75$ bits per character. Allowing for statistical patterns stretching back about 100 characters, Shannon estimated a figure of roughly 1 bit per character in that experiment. The estimate reflects the choice of reading material, the treatment of punctuation and capital letters, and what the readers already knew.

Sometimes even the second blank is easy. If the whole phrase has just appeared, a machine can copy it without knowing how to spell a single word. We can put a number on the value of that earlier sentence by measuring how much a compressed file grows.

### 5.4 Same news, different wording

The new announcement X reads `Train K743 will leave from platform 9.` Try three different lines immediately before it. A and B both say that K742 leaves from platform 8. A uses the same construction as X. B puts the platform first. C is about a frozen canal.

| Line | Sentence |
|:---|:---|
| A | Train K742 will leave from platform 8. |
| B | Platform 8 is where train K742 leaves. |
| C | The canal froze over just before dawn. |
{: .compression-table }

With one line break apiece, all four sentences occupy 39 bytes each. Python’s `zlib` compresses each line on its own to 47 bytes including overhead. Append X and compress the two lines together, though, and differences emerge.

| First line | Alone | With X | Added bytes |
|:---|---:|---:|---:|
| A | 47 | 56 | 9 |
| B | 47 | 70 | 23 |
| C | 47 | 82 | 35 |
{: .compression-table }

After A we spent only 9 extra bytes. We can reuse the opening `Train K74` from the first sentence. Once we’ve written the `3`, we’re back on familiar ground with ` will leave from platform `. [DEFLATE](https://www.rfc-editor.org/rfc/rfc1951) can represent a repeated string of bytes by specifying how far back to go and how many bytes to copy. It uses Huffman codes for literals and for length and distance symbols in compressed blocks. The longer the repeated phrase, the more work a short copy instruction can do.

![The two 39-byte lines differ at two digits. The 26 bytes between those digits match exactly.](/assets/img/posts/2026-12-14-compression/fig-54.svg){: width="920" height="470" }
_Figure 27. Each cell represents one byte. The span between the changed digits includes a space at each end, giving 26 consecutive bytes that could be copied from the first line._

B communicated the same fact but cost 14 bytes more than A. In B, `Platform` starts the sentence with a capital letter. The string ` will leave from ` is missing altogether. Two statements can mean the same thing and offer quite different material for copying.

<details markdown="1">
<summary>Reproduce the three size comparisons in Python</summary>

```python
from zlib import compress

A = (b"Train K742 will "
     b"leave from "
     b"platform 8.\n")
B = (b"Platform 8 is "
     b"where train K742 "
     b"leaves.\n")
C = (b"The canal froze "
     b"over just before "
     b"dawn.\n")
X = (b"Train K743 will "
     b"leave from "
     b"platform 9.\n")

def size(s):
    z = compress(s, 9)
    return len(z)

print(len(X), size(X))
for h in (A, B, C):
    a = size(h)
    b = size(h + X)
    print(a, b, b - a)
```

![Each first line compresses to 47 bytes. Appending X gives sizes of 56, 70 and 82 bytes.](/assets/img/posts/2026-12-14-compression/fig-d12.svg){: width="920" height="492" }
_Figure 27a. The left segment shows the size of the first line compressed alone. The right segment shows the increase when both lines are compressed together from scratch._
{: .nolineno }

Could we snip the last 9 bytes off the file and read X from them? Our program made a fresh file from the beginning every time. Appending X can even change the way the first sentence is encoded. The increments of 9, 23 and 35 bytes are **differences in size** between finished files. They reflect headers, block boundaries and the compressor’s choices, so we can’t read them as exact values of conditional entropy.

In [*Language Trees and Zipping*](https://arxiv.org/abs/cond-mat/0108530), Benedetto, Caglioti and Loreto used changes in compressed length to tell languages and authors apart and to explore relationships between languages. What counts as a resemblance depends on what the compressor can pick up. Change just the train number in an announcement and long stretches of bytes can be copied intact. Translate the same news into Korean and those stretches largely disappear.

</details>

Copying long stretches is useful at a station. But suppose the last line said “The platform has changed from 8 to 9.” When we reach the number in the next announcement, both 8 and 9 are there for the copying. What could help us give them different probabilities?

Even if K917 is a new service, a passenger can connect “Train K917” with “Passengers for K917”. They need never have seen either sentence in full. To fill an empty row in our probability table, we need a way to reuse evidence from sentences that were worded a little differently.

## 6. A job for a language model

In the Korean notice `8번에서 9번으로` (“from platform 8 to platform 9”), the ending after the first number marks the **old** departure platform and the ending after the second marks the **new** one. Earlier mentions of the same train might matter too. Instead of writing a rule for every combination of clues, we can ask a **large language model (LLM)** trained on how text continues to supply the probabilities.

### 6.1 Why the answer “8” isn’t enough

A **tokenizer** is a program that breaks a sentence into units the model can work with. A common word might get a token of its own. A space and a few letters might go together, or a single character might span several tokens. Each token has an integer ID. At each position the model produces a score, called a **logit**, for every ID in its vocabulary.

Here’s how the model in our experiment splits `K742 열차는 8번`, the opening of the announcement up to the platform number and its suffix. Each box contains one token. The symbol `␠` marks a space.

`K` `7` `4` `2` `␠열` `차는` `␠` `8` `번`

Suppose we’ve read seven tokens. An answer of “8” alone gives us nowhere to point if the next token turns out to be 9. To draw the ruler we need a width for every candidate. A logit can be negative and the scores need not add up to one, so we cannot use them directly.

We exponentiate each score to get a positive weight and divide by the sum of all the weights. This operation is called **softmax**. The resulting probabilities give the widths to lay out on the ruler, one per token. On the third announcement, after the same platform has come up twice, the interval for 8 is huge and the one for 9 barely a hairline. The figure below shows the first announcement, before either repetition.

Every token that might occur in the original needs a place. If we kept only the top few candidates, as in top-k generation, we’d need an escape code for the rest.

![The first seven Korean tokens and their IDs lead to a 3.96% probability for 8 and a 1.55% probability for 9 on the first pass.](/assets/img/posts/2026-12-14-compression/fig-61.svg){: width="920" height="552" }
_Figure 28. Qwen3.5-0.8B has read through the space before the first platform number. The bars show two candidates using their probabilities across the entire vocabulary._

If every token already has an integer ID, why bother with so much computation? Two words can have consecutive IDs without being remotely interchangeable. A language model built on the [Transformer](https://arxiv.org/abs/1706.03762) looks up a vector for each ID in an **embedding** table. Two instances of the same token start with the same lookup. Order and preceding words then give each position its own representation.

![A decoder embeds four input IDs and mixes information from visible positions. The last hidden state supplies four candidate scores.](/assets/img/posts/2026-12-14-compression/fig-neural.svg){: width="920" height="740" }
_Figure 29. In this toy decoder the pale squares mark visible inputs. A linear projection of the last hidden state gives one logit per candidate. Softmax converts all four scores together into next-token probabilities._

Take the two instances of `번` in `8번에서 9번으로`, “from platform 8 to platform 9”. At the first `번` the new platform hasn’t appeared. At the second, both numbers are available. A model can predict quite different Korean particles after those two instances of the same syllable.

In a typical **decoder-only Transformer**, attention brings in information from earlier positions and a small feed-forward network transforms the representation at each position. After many such layers, an output projection often called the **LM head** turns the last vector into one score per vocabulary entry. Each layer reuses its weights across positions, however long the sentence gets. This lets a pattern learned in one sentence supply probabilities for a previously unseen history without adding a row for every new context.

<details markdown="1">
<summary>Turning four scores into probabilities with softmax</summary>

Let’s go back to a tiny model with just four candidates, A, B, C and D. Suppose their scores are $\ln4,\ln3,\ln2,0$ respectively. **Softmax** takes the exponential of each score $z_j$ to get a positive number, then divides each of those numbers by their sum.

$$
q_j=\frac{e^{z_j}}{\sum_k e^{z_k}}.
$$

The exponentials are $4,3,2,1$. They add up to 10. We’ve just drawn the very ruler we used to send `ABAC` in Section 4. Had the model given us only the answer A, we’d have had no idea how to divide the remaining space among B, C and D. So our compressor takes the output of softmax directly, before the model generates any text. If we kept only the top-k candidates, we’d need an escape mechanism for any token in the original that failed to make the cut.

![Exponentiating four logits gives weights of 4, 3, 2 and 1. Dividing by ten gives probabilities of 0.4, 0.3, 0.2 and 0.1.](/assets/img/posts/2026-12-14-compression/fig-d13.svg){: width="920" height="562" }
_Figure 29a. Each middle square stands for one unit of weight after exponentiation. Dividing by the total gives each candidate its share of the coding interval._

</details>

### 6.2 How can the receiver draw the same ruler without the answer?

Something seems amiss. The sender has the entire announcement in front of it. The departure board has read only as far as `K742 열차는` (“Train K742…”). Ask the models at both ends “Which platform?” and the sender’s model could sneak a look at the rest of the text. The two ends would then draw different rulers.

The simplest rule is to **hide the unsent text even from the sender’s model**. That means splitting the work at the sending end. The model sees only what we’ve sent so far and works out how much width to give each candidate. Only then does the encoder look at the actual next symbol and choose its interval.

Here’s how that rule plays out at the board.

1. Both ends have seen the same start signal, so they draw the same first ruler.
2. The receiver finds the cell on that ruler that contains the number it received. That gives it the first symbol.
3. It feeds the symbol into its own model. It now has exactly the history the sender had when drawing the second ruler.

![After A, both sides use the same interval from 0 to 0.4. The sender selects B and the receiver locates 0.2 in B.](/assets/img/posts/2026-12-14-compression/fig-62.svg){: width="920" height="540" }
_Figure 30. The sender reads B in the original and selects the interval from 0.16 up to 0.28. The receiver recovers B because the point 0.2 falls in that interval._

If we can recover the first symbol, we can recover the second. Once we have the second, we can recover the third. **Neither model ever has to guess the next symbol correctly.** Both can be wrong as long as they’re wrong with the same probability table. Whenever the original text takes an unlikely turn, the sender has already paid the extra cost of pointing to a narrower interval.

Suppose the model favours A after `ABA`. If the source says C, the encoder must keep the C interval. The model at the board also favours A. But when the transmitted point falls in C’s interval, the decoder chooses C. **The model determines how wide the intervals are. The transmitted value determines which one to read.** That is how the board can show the right number even when the model’s favourite is wrong.

In [*Language Modeling Is Compression*](https://arxiv.org/abs/2309.10668), Delétang and colleagues compressed several kinds of data this way, using a language model for the probabilities and arithmetic coding to turn them into bits.

### 6.3 Keeping the next token out of sight

We need the same rule during training. The entire file is already in memory, so the model could in principle copy the answer. In a [Transformer](https://arxiv.org/abs/1706.03762), **self-attention** lets one position read information from other positions. For next-token prediction, a **causal mask** hides the future. Each position can use only the inputs up to and including itself.

Take `ABAC` again. Add a start marker at the front. At each position, set the target to the symbol immediately following the input.

![Given a start signal followed by A, B and A, the model predicts A, B, A and C in turn. Each position can see only the inputs up to that point.](/assets/img/posts/2026-12-14-compression/fig-03-targets.svg){: width="920" height="760" }
_Figure 31. The inputs and targets are offset by one position. The last row sees up to the final A and predicts C. In each row we read off the probability assigned to the target and add its cost to the total._

Why can we leave the diagonal visible in this picture without giving away the answer? The last input visible in the third row is B. What that row has to predict is **the A after B**. During training we already have the original text, so we can shift the targets by one position and work on all the predictions at once. Even if the model gets one prediction wrong, we give it the actual token from the text at the next position. This is called **teacher forcing**.

Does that sound familiar? When a model writes a novel on its own, even a word it wrote by mistake becomes part of the context for the next sentence. When a receiver decompresses a file, what it feeds back to the model is **the exact token it just recovered from the original**. The correct prefix that we supplied during training emerges one token at a time as we decode. That’s also why the decoder can’t work on all the rows at once.

<details markdown="1">
<summary>How self-attention gives future positions zero weight</summary>

In a [Transformer](https://arxiv.org/abs/1706.03762), self-attention works out how much information each position should draw from the others. Just before the platform number, for instance, it might help locate an earlier announcement with the same train number. We take the dot product of the **query** vector at the current position with the **key** vector at each position. The resulting scores determine how to mix the **value** vectors. In one attention head, the score that input position $i$ gives position $j$ is

$$
s_{ij}=
\begin{cases}
\mathbf q_i^\top\mathbf k_j/\sqrt d & j\le i,\\
-\infty & j>i.
\end{cases}
$$

Here $d$ is the dimension of the query and key vectors. Apply softmax to each row of scores and the hidden future positions get no weight, since $e^{-\infty}=0$. This restriction is called a **causal mask**. The softmax here decides how much to read from each position available so far. The softmax at the final output layer distributes probability over the vocabulary for the next token.

![At input B, masking the next A replaces its score with negative infinity. Softmax assigns it zero weight.](/assets/img/posts/2026-12-14-compression/fig-d14.svg){: width="920" height="556" }
_Figure 31a. In this example at the third input, the last A has the largest raw attention score. The mask gives it zero weight and the first three positions share the weight in a ratio of 1 to 2 to 1._

</details>

The four targets in Figure 31 are A, B, A and C. To score the model, we need the probability it assigned to each target at that particular step. These are probabilities of the **next symbol**, not the attention weights that tell the model which earlier positions to use.

## 7. Training a compressor without writing a compressed file

### 7.1 From four symbols to a training loss

Put the simple model from Section 4 in charge of the four predictions in Figure 31. It always gives A, B, C and D probabilities of 0.4, 0.3, 0.2 and 0.1, whatever the prefix. In each row we need only the probability assigned to **the symbol that actually arrived**.

| Prefix | Target | Probability | Cost (bits) |
|:---|:---:|---:|---:|
| Start | A | 0.4 | 1.322 |
| A | B | 0.3 | 1.737 |
| AB | A | 0.4 | 1.322 |
| ABA | C | 0.2 | 2.322 |
{: .compression-table }

The costs add up to **6.703 bits**, just what we got by narrowing the interval to 0.0096 and taking the negative logarithm. Sending the address took seven bits. For training, we divide the unrounded cost by four.

$$
\frac{6.703}{4}\approx 1.676\ \text{bits/token}.
$$

That’s the mean **cross-entropy loss** observed on this record. A real language model supplies a different table at every row. We still look up the target, take $-\log_2$ of its probability and average the costs.

Suppose we improve just the last row. After `ABA` the model doubles its probability for C from 0.2 to 0.4. The first three rows stay the same. Sending C costs one bit less and the mean drops by 0.25 bits per token. **Every doubling of the probability on the observed answer saves a bit.** Of course the extra room for C has to come from other candidates. Whether that choice pays off tomorrow depends on which of them arrives.

![Two bars for ABAC. Doubling the probability of the final C cuts the total from 6.703 to 5.703 bits.](/assets/img/posts/2026-12-14-compression/fig-71.svg){: width="920" height="484" }
_Figure 32. Each segment spans the ideal code length of one letter. A one-bit saving on C alone lowers the mean loss by 0.25 bits per token._

Now temporarily remove the part of the compressor that emits bits. We are left with a model reading the sentence and recording the probability of the correct next token. Let the sentence have $n$ tokens. Write $q_1,\ldots,q_n$ for the probabilities assigned to their actual values, each conditional on the preceding text.

$$
\begin{aligned}
W&=q_1 q_2\cdots q_n,\\
L&=-\log_2 W\\
 &=-\sum_{t=1}^{n}\log_2 q_t,\\
\mathcal L_{\rm bits}&=L/n.
\end{aligned}
$$

The first line is both the width of the final interval and the probability assigned to the entire text. The second is its ideal code length. The last gives the mean training loss per token in bits. We could replace `ABAC` with a novel and all three lines would still fit together.

![The four selected fractions for ABAC multiply to 0.0096, giving 6.703 bits in total and 1.676 bits per token.](/assets/img/posts/2026-12-14-compression/fig-objective.svg){: width="920" height="608" }
_Figure 33. Each top bar highlights the probability of the observed token. Their product is the width of the final interval, shown enlarged. Average its ideal code length over the four targets to obtain the training loss._

Training supplies the correct tokens, so we can read off their probabilities. We needn’t compress the text, measure a file, nudge a weight and compress it all over again. Giving the observed sequence more probability widens its interval and shortens its ideal description. This is where **maximum likelihood** in statistics and **minimising cross-entropy** for next-token prediction meet.

### 7.2 What can a single answer tell us about an average?

In Section 3 we took an average using today’s probabilities $P$. Here we’ve seen C follow `ABA` exactly once. How do those accounts fit together?

Imagine 100 trials under the same conditions. If A turns up 40 times, we include its cost 40 times in the total. When we divide by 100, A automatically gets weight $40/100$. Averaging the observations gives a cross-entropy weighted by the frequencies we saw. As those approach the underlying probabilities, we get a better estimate of what we’ll pay on average. The 1.676 from our four symbols alone can’t tell us the true entropy of the service.

![The top four rows of the grid represent the 40 occurrences of A in 100 observations.](/assets/img/posts/2026-12-14-compression/fig-72.svg){: width="920" height="462" }
_Figure 34. Each square is one observation. Adding 1.322 bits each time A occurs gives that cost a weight of 40% in the sample mean._

In practice we see a great many different contexts. The model shares its parameters across all of them. Even if it sees an announcement for `K742` just once, other trains give it plenty of chances to learn the phrase `승강장에서 출발합니다` (“will leave from platform…”). To find out how much that knowledge helps with a train it’s never seen, try sending announcements we held out of training.

Training measures how sensitive the loss is to each parameter and nudges the parameters in a direction that lowers the average over many examples. The file might stay at seven bits for quite a while. The loss already falls when the probability of the observed symbol rises from 0.20 to 0.21. Even a tiny improvement gives a learning signal.

To see how much that improvement helps, try a fresh message. Here is a small synthetic timetable. The model predicts only 8 and 9 and uses one probability table throughout. Ten training notices all say 8. Ten separate test notices contain nine 8s and one 9.

![In a binary example, training loss keeps falling as the forecast for 8 rises. Held-out loss reaches its minimum at 90%.](/assets/img/posts/2026-12-14-compression/fig-heldout.svg){: width="920" height="616" }
_Figure 35. The training sample contains ten 8s. The held-out sample contains nine 8s and one 9. At 99.9% confidence in 8, that single 9 costs almost ten bits and brings the held-out mean back up to nearly one bit._

Raise the probability of 8 from 90% to 99.9%. Mean training loss drops from about 0.152 to 0.0014 bits. On the test notices the loss more than doubles, from about 0.469 to 0.998 bits. The lone 9 now has probability 0.1%, so it costs nearly ten bits by itself. Both forecasts still get nine of the ten test cases right.

This is **overfitting**. An increasingly good fit to the training record can make the next record harder to compress. To test performance on unfamiliar writing, set aside the evaluation text before adjusting the weights and reveal only the prefix at each prediction. Recognising a repeated line after seeing it once and predicting a brand-new first line are different accomplishments.

<details markdown="1">
<summary>From one target to the cross-entropy and KL of a whole sequence</summary>

After `ABA` came C. If we’ve seen that context only once in our lives, how could we possibly know the true conditional probability of C?

Make a table that records just the answer we saw at that position. It’s a **one-hot** vector $y=(0,0,1,0)$ with a 1 for C and zeros everywhere else. The model gave us $q=(0.4,0.3,0.2,0.1)$. The cross-entropy of these two tables is

$$
\begin{aligned}
-\sum_j y_j\log_2 q_j
&=-\log_2 0.2\\
&\approx 2.322\ \text{bit}.
\end{aligned}
$$

We had only one answer, so all the other terms dropped out. This number tells us what we paid on this one occasion. We still don’t know the true probability table $P$. Suppose we could draw a fresh answer in the same context. Some days we might record 1.322 bits for A and on others 3.322 bits for D. Weight all those costs by how often they occur and the average is $H(P,q)$.

Write $x_{<t}$ for the prefix before position $t$ and $x_{1:n}$ for the sequence from 1 through $n$.

Now let the model give us a different table for every prefix. Write $q_\theta$ for the model with parameters $\theta$ and $x_t$ for the $t$th token in the original. Multiply the widths we actually chose and take the negative logarithm.

$$
\begin{gathered}
Q_\theta(x_{1:n})
=\prod_{t=1}^n q_\theta(x_t\mid x_{<t}),\\
\begin{aligned}
L_\theta&=-\log_2 Q_\theta(x_{1:n})\\
&=-\sum_{t=1}^n \log_2 q_\theta(x_t\mid x_{<t}).
\end{aligned}
\end{gathered}
$$

The first line gives the probability the model assigns to one file. The second gives the ideal number of bits it takes to send that file. Even when we redraw the ruler at every step, the widths still multiply, so the bound on the final rounding cost from Section 4 still holds. There’s one condition. The probabilities $q_\theta$ in the formula have to match the ones the encoder actually uses. We’ll soon measure how far apart the two can be on a computer.

![Cumulative code length reaches 1.322, 3.059, 4.381 and 6.703 bits as A, B, A and C arrive.](/assets/img/posts/2026-12-14-compression/fig-d15.svg){: width="920" height="526" }
_Figure 35a. Each step adds the loss on one observed token. The last rise measures the cost of C given ABA._

Let’s take the calculation one step further. If the original text comes from a distribution $P$, we can write down the ideal length the model pays on average. At each step, $P_t$ and $q_t$ are the true distribution and the model’s distribution, both conditioned on **the same past**.

$$
\begin{aligned}
\mathbb E_P[L_\theta]
&=H(X_{1:n})\\
&+\sum_{t=1}^n\mathbb E_{X_{<t}}\!
  \left[D_{\mathrm{KL}}(P_t\Vert q_t)\right].
\end{aligned}
$$

We’ve applied the formula comparing yesterday’s code with today’s to each context and added up the results. The source determines the first term. Training can bring down the second. Even a model that can read a longer context may end up paying more if it picks out the wrong train number.

</details>

<details markdown="1">
<summary>Why the other scores change when the target is C</summary>

Let $y=(0,0,1,0)$ mark the target and $q=(0.4,0.3,0.2,0.1)$ give the predicted probabilities.

Pass the scores and the target ID to [PyTorch’s CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) and the usual result is in **nats**, the units we get with natural logarithms. At a single position with target $c$, without class weights or label smoothing, the loss is

$$
\begin{aligned}
\ell&=-\ln q_c\\
&=-z_c+\ln\sum_k e^{z_k}.
\end{aligned}
$$

Looking at the first term alone, we might think we could just keep raising the score of the right answer, C. But the second term contains the softmax denominator, and every candidate contributes to it. Let’s see how the loss changes when we nudge the $j$th score. Only when $j=c$ does the first term contribute $-1$. Differentiating the second gives us $e^{z_j}$ divided by the sum of all the exponentials.

$$
\frac{\partial\ell}{\partial z_j}=q_j-y_j.
$$

| Candidate | Model $q$ | Observation $y$ | Gradient |
|:---|---:|---:|---:|
| A | 0.4 | 0 | +0.4 |
| B | 0.3 | 0 | +0.3 |
| C | 0.2 | 1 | −0.8 |
| D | 0.1 | 0 | +0.1 |
{: .compression-table }

Imagine we could move the scores independently. A step opposite the gradient would raise C’s score and lower the others. Among the wrong answers, A had a bigger share than D, so its score would fall further. In a neural network we send this signal back through the layers to find the gradients of the shared parameters. What we learn from one sentence changes the price of another.

![The negative logit gradient points right for C and left for A, B and D, with A falling furthest.](/assets/img/posts/2026-12-14-compression/fig-d16.svg){: width="920" height="508" }
_Figure 35b. The arrows point opposite the gradient. If we could adjust each logit independently, C would rise and A would fall furthest among the wrong answers._

</details>

<details markdown="1">
<summary>Other losses can give the same accuracy. Why use a logarithm?</summary>

Several [scoring rules](https://arxiv.org/abs/1104.2224) reward an honest probability forecast. For example, the squared distance between a forecast vector and the one-hot vector is also smallest on average when we report the true probabilities. That score, though, reads every entry, including all the ones for the wrong answers.

Let’s add a constraint. There are at least three possible outcomes. We look only at the probability assigned to the outcome we observe and charge a cost using the same differentiable function $f$ for every outcome. Assume all the probabilities are positive. For every true distribution $p$, we want the expected cost $\sum_i p_i f(q_i)$ to have its unique minimum at $q=p$.

Keep the total at 1 by increasing $q_i$ a little and decreasing $q_j$ by the same amount. At the optimum there can be no first-order improvement in either direction. It follows that

$$
p_i f'(p_i)=p_j f'(p_j).
$$

If two probabilities add up to less than 1, we can compare them directly by giving the remainder to a third outcome, or sharing it among the remaining outcomes if there are more. If they add up to 1 or more, choose a small positive probability that can pair with either and compare each to that. It follows that $u f'(u)$ is constant for all $0<u<1$. Integrating gives $f(u)=a\ln u+b$. For a minimum we need $a<0$. Once we choose the unit and the zero point, we’re back to the negative logarithm.

![Expected log loss against probabilities 0.5, 0.3 and 0.2 reaches its minimum at the same forecast.](/assets/img/posts/2026-12-14-compression/fig-d17.svg){: width="920" height="572" }
_Figure 35c. Hold C at 0.2 and transfer probability between A and B. The expected loss rises on either side of A’s true probability of 0.5._

</details>

### 7.3 Comparing two models on the same message

With one fixed tokenizer and the same text, a smaller average cost per token means a lower total cost. We multiply by the same number of tokens either way. Change the tokenizer, though, and the number of tokens can change too.

If both tokenizers let us recover the original exactly, we can ask how many **bits each model needs for the same bytes**. Dividing the total by the original byte count gives us bits per byte.

![A 100-byte text splits into 50 or 25 tokens. Both encodings cost 100 bits.](/assets/img/posts/2026-12-14-compression/fig-73.svg){: width="920" height="484" }
_Figure 36. The lower bar has twice as many bits per token but half as many tokens. Each model spends one bit per original byte._

Suppose two models split the same 100 bytes into 50 and 25 tokens. At two and four bits per token respectively, both spend 100 bits on the full passage. The model that has to predict a longer stretch at each step looks worse per token. Measured per byte of the original, both cost one bit. **What counts as one prediction** matters to the comparison.

<details markdown="1">
<summary>Converting between loss, perplexity and bits per byte</summary>

Base-two logarithms give bits. Natural logarithms give nats.

Suppose we score $N$ target tokens and the mean loss in natural logarithms is $\bar\ell$. We can read the same record three ways.

$$
\begin{aligned}
\text{bits/token}&=\bar\ell/\ln2,\\
\text{perplexity}&=e^{\bar\ell}=2^{\text{bits/token}},\\
\text{bits/byte}&=\frac{N\bar\ell}{B\ln2}.
\end{aligned}
$$

Here $B$ is the number of bytes in the corresponding original text. If the mean loss drops by 0.1 nat on a million evaluation tokens, an ideal code using the same probabilities saves about $100{,}000/\ln2=144{,}270$ bits. That’s about 18 kB. The actual file size changes in steps as the length rounds up. During training we track the log probabilities, which give us a smooth loss we can differentiate.

A **perplexity** of 4 means we pay the same average price as we would to choose among four equally likely candidates every time. Does that mean there were really four candidates left? Give two successive targets probabilities of $1/2$ and $1/8$ and the mean cost is still $(1+3)/2=2$ bits, for a perplexity of 4. Perplexity is the reciprocal of the geometric mean of the target probabilities.

![Target probabilities of one half and one eighth yield the same four-bit total as two probabilities of one quarter.](/assets/img/posts/2026-12-14-compression/fig-d18.svg){: width="920" height="462" }
_Figure 36a. One bit followed by three gives the same mean as two bits twice. Both pairs have a perplexity of four._

Return to our two ways of splitting the same 100 bytes. The first model has perplexity 4 and the second 16. That fourfold difference comes despite the identical number of bits for the text. [When tokenizers and context lengths differ](https://huggingface.co/docs/transformers/perplexity), a fair comparison takes a little care. Can we recover the original bytes? How much earlier context do we retain as we slide the window along? At which token do we start counting the cost?

</details>

In next-token **pretraining**, as in [the training of Llama 3](https://arxiv.org/abs/2407.21783), reducing the cost of the observed text is a training objective. **Post-training** can also teach a model which replies people find more helpful. The model that gives the best answer in conversation might well differ from the one that sends a document in the fewest bits.

![For the same prefix, one training example supplies the next digit 9 and the other records a reader’s choice between two replies.](/assets/img/posts/2026-12-14-compression/fig-tuning.svg){: width="920" height="536" }
_Figure 37. Both replies start with 9. If the passenger prefers the reply that mentions the old platform too, that choice gives the model another signal about what helps the reader._

<details markdown="1">
<summary>Scoring just the reply or learning from another model</summary>

Imagine a conversation with a long question from a passenger and a short reply from a member of the station staff. In a form of **supervised fine-tuning** where we show the model the question and charge loss only on the reply, both ends get the question as free context. We can ask how well the model compresses the reply given the question, or how well it compresses the entire conversation. Those are different measurements.

![Two identical exchanges scored on either the full conversation or just the reply tokens.](/assets/img/posts/2026-12-14-compression/fig-d19.svg){: width="920" height="470" }
_Figure 37a. The model reads the question in both cases. In the lower row it uses the question as context and pays loss only on the reply._

In [knowledge distillation](https://arxiv.org/abs/1503.02531) a large model can show a smaller one its whole table of probabilities. Even in an example where the right answer is 9, the student gets to see whether the teacher gave 8 a fighting chance or nearly ruled it out. For the same vocabulary and context, write $T$ for the teacher’s distribution and $S$ for the student’s. Then

$$
H(T,S)=H(T)+D_{\mathrm{KL}}(T\Vert S).
$$

With the teacher fixed, there’s nothing the student can do about the first term. It can work on reducing the extra cost of sending the teacher’s messages with the student’s table. If the teacher favoured the old platform, the student may pick up that mistake along the way.

We can also collect records of people comparing two replies and choosing the more helpful one. [InstructGPT](https://arxiv.org/abs/2203.02155) learned a reward model from human preferences. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) trains on the relative log probabilities of the preferred and rejected replies, using a reference model for comparison. Now the model can learn from an extra observation, the reader’s choice. The model people like best in conversation needn’t be the one that sends every token of the original documents at the lowest total cost.

</details>

At the station we have one more point of comparison. Our first little display needed just one bit to say that a whole line was a repeat. How close can a language model get to that one bit?

## 8. Three announcements for the same train

### 8.1 From 207.7 bits to 1.2 bits for a line

Back at the station, we put [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) to work with its publicly released post-trained weights. We made two files, one for each language.

> K742 열차는 8번 승강장에서 출발합니다. K742 열차 이용객은 8번 승강장으로 와 주세요.

> Train K742 will leave from platform 8. Passengers for K742, please go to platform 8.

Each file contains **three identical copies of the announcement**, each with a line break at the end. One line takes 114 bytes in Korean and 85 in English, both in UTF-8. With this tokenizer, that works out to 34 tokens in Korean and 28 in English.

We gave the model a single `<|endoftext|>` token at the start of each file. Both ends know this starting signal, so we didn’t charge for it. We skipped the chat prompt and fed in the original text one token at a time. **Just before** feeding in each token, we read off the probability the model had assigned to it.

| Announcement | Korean (bits) | English (bits) |
|:---|---:|---:|
| First copy | 207.698 | 160.676 |
| Second copy | 6.421 | 6.340 |
| Third copy | 1.235 | 1.025 |
| All three copies | 215.353 | 168.041 |
| Starting fresh each time | 623.093 | 482.027 |
{: .compression-table }

For each copy we added up the costs of its tokens. We used the unrounded numbers for the totals. The last row is three times the cost of the first copy. If we clear the model’s memory before each announcement, we give it exactly the same input each time.

The first Korean announcement cost 207.7 bits. When the `K` at the start of the second line comes up, the model can’t yet tell whether we’re repeating ourselves or announcing another train. But then along comes the same train number, followed by the same Korean particle and the same platform number. The cost of the entire second line drops to 6.4 bits. By the third line, all 34 tokens together cost less than 1.24 bits. We haven’t changed a single weight in the model.

![Three rows of 34 tokens show how surprisal changes at each position in the Korean announcement.](/assets/img/posts/2026-12-14-compression/fig-81.svg){: width="920" height="558" }
_Figure 38. Each column tracks one token position. Darker cells mean the model gave the observed token less probability. The scale stays fixed across all three readings._

Our plain repeat flag cost two bits for the second and third lines together. The model’s ideal cost for those lines was about 7.66 bits. For an exact repeat, the simple rule wins. What happens when the line is almost the same?

{% include interactive/article-lab.html id="surprisal-tokens" %}

With **한국어** selected, press **First number**. Each line has a **pair** of bars. They price 8 and 9 given exactly the same preceding text at that position. The totals count only the digit in the selected message. Keep 8 for now. By the third line, how much does the first 8 cost? In the highlighted token, `␠` marks a space and `↵` a line break.

### 8.2 Why the two 9s have different prices

We can read the probability of 9 off the very same ruler we used for 8. Each digit takes one token at this position.

| Korean announcement | Cost of 8 (bits) | Cost of 9 (bits) |
|:---|---:|---:|
| First copy | 4.6599 | 6.0124 |
| Second copy | 0.1127 | 5.7032 |
| Third copy | 0.0019 | 12.2648 |
{: .compression-table }

The gap between 8 and 9 is about 1.35 bits on the first line. By the first platform number on line three, the model gives 8 about 99.867% and 9 about 0.0203%. The remaining probability goes to other tokens. Choosing 9 here costs **12.263 extra bits**.

<details markdown="1">
<summary>Getting the extra cost from a ratio of probabilities</summary>

$$
\begin{aligned}
\Delta L
&=-\log_2 q(9)+\log_2 q(8)\\
&=\log_2\frac{q(8)}{q(9)}\\
&\approx12.263\ \text{bit}.
\end{aligned}
$$

The interval for 8 is about 4,915 times as wide as the interval for 9. To get the departure board to display a 9, we have to pinpoint the location that much more precisely. That one digit costs nearly ten times as much as the entire third announcement originally did.

![Starting from the probability of 8, it takes just over twelve halvings to reach the probability of 9.](/assets/img/posts/2026-12-14-compression/fig-d20.svg){: width="920" height="450" }
_Figure 38a. Each step to the right halves the probability and adds one bit. A probability ratio of about 4,915 to one translates into a gap of 12.263 bits._

</details>

The platform number comes up twice in each announcement. If we change both 8s in the third copy to 9s, will the ideal code length increase by $2\times12.263$ bits? As soon as the receiver recovers the first 9, the context changes. The 9 in the first sentence may be an excellent clue to the 9 in the second. In the table we’ve only looked up the price of 9 at a single position, keeping the prefix exactly the same. The original totals above still refer to the unchanged announcements.

So I left the first two copies alone, changed both 8s in the third to 9s, and sent the file again.

> K742 열차는 **9**번 승강장에서 출발합니다. K742 열차 이용객은 **9**번 승강장으로 와 주세요.

Just before the first 9, the model gave that digit a probability of 0.0203%. A few words later, just before the second 9, the probability had risen to **87.32%**. The first 9 cost 12.265 bits. Repeating the news cost just 0.196 bits.

![Surprisal at each position on line three. The first 9 costs 12.265 bits and the second costs 0.196 bits.](/assets/img/posts/2026-12-14-compression/fig-82.svg){: width="920" height="520" }
_Figure 39. The tallest bar marks the first 9. The second 9 costs so little that its dot sits just above the horizontal axis. By then the model has read the change of platform in the first sentence._

Changing the platform also nudged the combined cost of the other 32 tokens from 1.233 to 2.301 bits. The entire third announcement went from 1.235 to 14.761 bits. Changing both digits cost a total of **13.53 extra bits**. The first digit changed the price of the second. Here are the [code that encoded and decoded both files](/assets/data/compression/change.py) and [the two measurements, token by token](/assets/data/compression/change.json).

In the [token experiment](#lab-surprisal-tokens), choose **Change both to 9** for line 3. Compare **First number** with **Second number**. By the second occurrence, the receiver has decoded the first 9 and can use it too. The cumulative cost rises sharply at the first 9 and barely moves at the second. The model weights have not changed. The text available to both sides has.

On the first display, replacing the third line instead of repeating it added 912 bits. Here the model **put the correction to work as soon as it saw the first 9**. We could still use all the familiar parts of the announcement.

### 8.3 What arrived at the board in 31 and 33 bytes

The model’s probabilities gave a cost of 215.353 bits for the Korean file with 8 on all three lines. The actual coder nudged those probabilities onto an integer grid. Every candidate got at least one slot so we could transmit even the rarest token. On that grid, the same text cost 213.274 bits. Some rare tokens gained space at the expense of others, so the adjustment can go either way on an individual file.

Just as we did for `ABAC`, we picked a whole binary cell inside the final interval. Its address took 214 bits. Two zero bits at the end brought that up to 27 whole bytes. A four-byte header tells the receiver how many tokens to read and how many bits belong to the address. The total is **31 bytes**.

Changing the third line stretched the address to 227 bits. Five zeros complete the last of 29 bytes, and the same size header brings us to **33 bytes**. That’s how an extra 13.53 ideal bits translated into two extra bytes on disk.

| Korean file | 8, 8, 8 | 8, 8, 9 |
|:---|---:|---:|
| Model (bits) | 215.353 | 228.880 |
| Integer grid (bits) | 213.274 | 226.800 |
| Address (bits) | 214 | 227 |
| Padding (bits) | 2 | 5 |
| Header (bits) | 32 | 32 |
| File (bytes) | **31** | **33** |
{: .compression-table }

The first two rows estimate the cost of the same text using two probability tables. Only the address, padding and header go on the wire. The extra $13+3=16$ bits account for both extra bytes.

![The two packets have four-byte headers followed by 27 or 29 bytes of address and padding.](/assets/img/posts/2026-12-14-compression/fig-83.svg){: width="920" height="582" }
_Figure 40. Each cell holds one byte. From left to right, each packet contains a header, an address and zero padding. The address grew by 13 bits and the padding by three._

<details markdown="1">
<summary>Read the 31 bytes in hexadecimal and decode the header</summary>

Here’s the file with three identical announcements. Each pair of hexadecimal digits is one byte.

```text
00 66 00 D6 04 88 2D E8
03 A2 F3 DC FC 6B 26 41
FE F7 30 64 48 73 6F C1
C7 79 E9 4B 70 B2 18
```

The first two bytes, `00 66`, give $6\times16+6=102$. The header tells us the **total token count**. Here that happens to be three lines of 34 tokens each. It doesn’t tell us how many lines there are or where each one ends. The next pair, `00 D6`, gives $13\times16+6=214$. Of the next 27 bytes, the first 214 bits carry the address. The last two bits are padding.

![The header gives 102 tokens and 214 address bits. The last two bits of the final byte are padding.](/assets/img/posts/2026-12-14-compression/fig-d21.svg){: width="920" height="496" }
_Figure 40a. The header pair 00 D6 tells the decoder where the address ends. It reads six bits from the last byte, 0x18, and discards the two trailing zeros._

</details>

<details markdown="1">
<summary>Converting probabilities to an integer grid</summary>

The ruler the computer drew differed slightly from the model’s probability table. We gave both ends a ruler with $M=2^{24}$ equal divisions. The model has $V=248{,}320$ possible outputs. To keep tiny probabilities from rounding down to zero, we set aside one division for every ID, then shared out the remaining $M-V$ divisions according to the probabilities.

Line up the IDs in order, starting at 0. Let $F_i$ be the sum of the probabilities of all IDs below $i$. Let $C_i$ be the integer mark where the interval for ID $i$ begins.

$$
\begin{aligned}
F_i&=\sum_{j<i}q_j,\\
C_i&=i+\lfloor(M-V)F_i\rfloor,\\
\tilde q_i&=(C_{i+1}-C_i)/M.
\end{aligned}
$$

We fix the endpoints at $C_0=0$ and $C_V=M$. From one boundary to the next, $i$ increases by 1 and the rounded-down cumulative term can never decrease. So every interval is at least one division wide. If we rounded each probability separately, we might reach the end of the ruler and find that the widths didn’t quite add up.

![On a 16-slot grid, rounding the cumulative boundaries can leave C with no slots. Reserving one per candidate keeps C available.](/assets/img/posts/2026-12-14-compression/fig-d22.svg){: width="920" height="534" }
_Figure 40b. With a probability of 1%, both boundaries of C round down to the same mark. Reserve one slot per symbol before dividing the remaining twelve and C stays encodable._

Take the first English token, `Train`. Its original cost was 28.714 bits. On a ruler that guarantees at least one division per token, it costs 24 bits. Other tokens pay for the space we set aside for rare ones. The change can save us bits on a particular file. The inequality in Section 3 was about the average.

</details>

| Stage | Korean | English |
|:---|---:|---:|
| Original text (bytes) | 342 | 255 |
| Model probabilities (bits) | 215.353 | 168.041 |
| Integer ruler (bits) | 213.274 | 165.109 |
| Binary interval (bits) | 214 | 166 |
| Including the header (bytes) | 31 | 25 |
| zlib at level 9 (bytes) | 110 | 82 |
{: .compression-table }

For every byte in the original Korean file, the model’s ideal cost is $215.353/342\approx0.630$ bits. With the header and padding, we actually sent $31\times8/342\approx0.725$ bits per original byte. The first number tells us how well the model predicted the text. The second tells us what to put on the station’s bill.

Return to the two Korean files: one announces platform 8 three times; the other switches to 9 in the third announcement. How close are their compressed bits to the [coin tosses in Section 3.4](#34-compressed-bits)? We know where to expect zeros at the end, and we wrote lengths into the header. I took the [two recorded packets](/assets/data/compression/change.json), stripped off the header and padding, and kept **only the binary addresses**.
{: id="shared-address" }

The 214-bit address contains 108 zeros and 106 ones. The 227-bit address has 115 zeros and 112 ones. Both look evenly balanced. Then I laid the addresses side by side. **Their first 210 bits agree exactly.**

![The 214-bit and 227-bit addresses agree through bit 210. Their first difference is a 0 versus a 1 at bit 211.](/assets/img/posts/2026-12-14-compression/fig-shared-address.svg){: width="920" height="682" }
_Figure 41. The bars show the two full address lengths at the same scale. The lower panel shows the actual bits from position 206 onwards. The first address ends at bit 214. The blank space after it contributes no bits._

The files share two entire announcements and the start of the third, through `K742 열차는`. The same model reading the same prefix narrowed the interval in exactly the same way up to that point. For two independent streams of coin tosses, reading one stream gives us no advantage in predicting the next bit of the other. These two announcements were related from the start. Counting zeros and ones in each file would never have revealed the connection.

Once again it matters what the receiver already knows. If it had the first address on hand, we could instruct it to copy the first 210 bits and send only the remaining 17 bits of the new address. We would still have to encode the copy length and tell the board where the address ends. In this experiment the board started afresh each time. **How far could it get with the shared language model, and where did it need the bits from the wire?**

### 8.4 What did the receiver have in advance?

We cleared the model’s stored computations before decoding. The receiver started with the shared model and start signal, plus the header and binary address it had received. In the experiment in Section 4 we picked the midpoint of the binary interval. Here it’s easier to use the left endpoint. We made sure the whole interval fits, so either point takes us down the same path.

![An encoder and decoder with shared weights, tokenizer and arithmetic exchange a 31-byte packet.](/assets/img/posts/2026-12-14-compression/fig-84.svg){: width="920" height="580" }
_Figure 42. Both ends already have the model and tokenizer. To recover the message, they must also compute identical intervals from the same prefix._

Each time we recovered a token, we worked out the relative position of our point within that token’s interval and fed just the recovered ID back to the model. At the end we compared every output ID with the corresponding input ID. Then we turned the IDs back into text and compared the UTF-8 bytes too. Both checks passed in both languages.

It’s worth stopping **at the instant the board reads the first 9**. I opened the 31-byte and 33-byte packets separately and recorded the decoder state just before the platform number. A Korean line has 34 tokens. Two complete lines plus `K742 열차는␠` on the third account for $34\times2+7=75$ tokens. The platform is **token 76**.

So far both boards have reconstructed identical text, down to the space. With identical inputs they both put about 99.87% probability on 8. On the integer ruler of 16,777,216 slots, the interval for 8 starts at 18,459 and ends just before 16,525,409. Reserving a slot for every candidate first brings the share of 8 down from 99.87% to about 98.39%. The neighbouring interval for 9 occupies only 3,360 slots, from 16,525,409 up to but excluding 16,528,769.

![At token 76 both packets use the same scale. The 31-byte packet lands in 8 and the 33-byte packet in 9.](/assets/img/posts/2026-12-14-compression/fig-replay.svg){: width="920" height="704" }
_Figure 43. The lower scale magnifies just the 3,360 slots assigned to 9. The dot on this scale is the position computed from the packet with the change._

What differed was **the position read on that ruler**. The 31-byte packet selects slot 3,960,549, well inside 8. The 33-byte packet selects slot 16,526,724. Subtract the left boundary for 9 and compare the difference with the width of the interval.

$$
\begin{gathered}
16{,}526{,}724 - 16{,}525{,}409\\
=1{,}315 < 3{,}360.
\end{gathered}
$$

That puts us 1,315 slots inside the interval for 9. The board reads 9. Nobody sent the integer 16,526,724 separately. The board started with the **address of the entire text** in its packet and successively zoomed into the intervals for the first 75 tokens, just as we did with `ABAC`.

The model drew the same ruler for both boards, with 8 the clear favourite. **The bits from the station office located the point on that ruler.** The first difference at bit 211 does not make that bit a platform number. The board needs the context it has already decoded to interpret the address.

The two boards now feed different digits to their models. One has seen 8 and the other 9. **In this experiment, the model assigned different probabilities to the very next token.** This is where the first 9 starts to change the prediction of the second. The [decoder replay](/assets/data/compression/replay.py) records both the model’s favourite ID and the ID selected by the decoder. Here are the [measured boundaries and positions for the two packets](/assets/data/compression/replay.json).

The table alone can’t tell us whether it’s cheaper to install a language model than to use `zlib`. A `zlib` stream needs a decompressor. The 31-byte file needs a model, a tokenizer and numerical rules that give both ends identical intervals. If a new station has none of them, it has to pay that cost before it can read the first announcement.

<details markdown="1">
<summary>Counting the cost of the model with Minimum Description Length</summary>

Suppose we send our announcement to a small station that has just bought its first departure board. It has neither Qwen nor the tokenizer. If we post those 31 bytes to the station, can the new board read even the first letter?

The board has no ruler on which to look up the letter `K`. To read that one letter it needs the model, the vocabulary and the rules for doing the arithmetic. Leave those costs off the bill and we can make a file look as small as we like. We could install an entire novel on the receiver and send a short number meaning “Open that book.”

One version of **Minimum Description Length** counts both the bits needed to describe the model and the bits needed to describe the data once the receiver has that model. Here $M$ stands for the model we need to send. We’ve finished using that letter to count divisions on the ruler.

$$
L_{\text{total}}=L(M)+L(D\mid M).
$$

Suppose the model costs us an extra billion bytes to send compared with a simpler compressor, and we save 79 bytes per file. The 79 comes from the difference of $110-31$ in our Korean example. It would take about 12.66 million files to earn back the initial expense. The billion bytes are hypothetical and the calculation assumes the same saving on every file. If two phones already have the same model installed for other reasons, there’s little sense in charging the installation to this particular message. We still have to pay for computation, power and keeping the versions in sync.

![Cumulative savings at 79 bytes per file meet a hypothetical one-billion-byte setup cost at about 12.66 million files.](/assets/img/posts/2026-12-14-compression/fig-d23.svg){: width="920" height="568" }
_Figure 43a. The rising line adds 79 bytes saved per file. It crosses the assumed setup cost after about 12.66 million files._

</details>

The experiment in Section 8.1 reads two sets of measurements: [the repeated announcements](/assets/data/compression/trace.json) and [the run with a platform change](/assets/data/compression/change.json). No model download is needed in the browser. To reproduce the measurements, see the [baseline code](/assets/data/compression/measure.py), the [platform change experiment](/assets/data/compression/change.py) and the [setup instructions](/assets/data/compression/README.txt).

<details markdown="1">
<summary>Numerical precision and conditions for reproducing the packets</summary>

To make it easy to follow this short example all the way through, we kept both ends of the interval as large integers in Python. We ran the model on a single CPU thread using the bfloat16 weights from the checkpoint. We converted the output logits to float64 before normalizing and summing the probabilities. Two computers running a model with the same name won’t necessarily draw the same integer ruler. A boundary shift of just one division can change which token the receiver reads. From then on, the two ends work with different prefixes. We’ve verified the packet within one computing environment. To put it away for someone to open years from now, we’d need a file format that also specifies how to reproduce the numerical calculations.

![A one-slot shift in a boundary maps the same point to B at the encoder and A at the decoder.](/assets/img/posts/2026-12-14-compression/fig-d24.svg){: width="920" height="494" }
_Figure 43b. Both arrows mark the same position. Shift the boundary one slot to the right and the two ends will also use different prefixes for their next prediction._

</details>

We can finally put our simple display and our model-equipped board on the same scale. Both restore the same Korean text exactly. Assume a link that can carry individual bits, with the required rules or model already at both ends.

![The same edit adds 912 bits to the repeat-flag stream and 16 bits to the packet encoded with a shared model.](/assets/img/posts/2026-12-14-compression/fig-account.svg){: width="920" height="660" }
_Figure 44. In each pair, the upper bar shows the cost of repeating the same announcement. The lower bar shows what it costs to change the platform on the third line. The plus signs show the additional bits in each case. The bottom pair includes headers and padding._

The repeat flag earns its keep from the second identical line onwards. Change two digits and it has to send the whole line again. The language model can use familiar Korean expressions even on the first line, and still predict the train number and much of the wording after the platform changes. For this edit the extra traffic falls from 912 bits to 16. The decisive difference is **how much of what the receiver already knows the code can put to use**.

## 9. What if we let the model fill in the board?

A station manager might still prefer to insert the train and platform numbers into a fixed template. For a board that uses only that format it’s a much simpler solution. A language model can help us transmit unfamiliar wording too. Can it also read that wording and decide what the board ought to say?

This time the transmitter sends no address containing the answer. We give the model the preceding text and leave the last digit blank. Until now the question was **how many bits would it cost to send a 9?** Now it’s **which would you put on the board, 8 or 9?**

![After ABA, A has the widest interval, but the transmitted point for ABAC lies inside C.](/assets/img/posts/2026-12-14-compression/fig-90.svg){: width="920" height="574" }
_Figure 45. Greedy generation picks A, the largest interval. The decoder of the earlier ABAC message follows the transmitted point to C using the same distribution._

Stop after `ABA`. Until now someone with the original has specified a point in C’s interval. Remove that address and all the model has to go on is a forecast of 40% for A, 30% for B, 20% for C and 10% for D. **Greedy decoding** picks the most likely candidate, A. With **sampling** from the distribution we might draw C, but we have no way of checking whether it was the letter the sender had in mind.

We tried a simple form of sampling in Section 3.4 when we unplugged the wire and fed coin tosses to the board. One fixed codebook gave us plausible train reports. A language model updates its distribution after each token it draws. That can give us a fluent announcement. The station still has to supply today’s departure platform for K742.

A more interesting case arises when the context contains enough evidence to work out the answer. Write the platform change explicitly, then ask the model to use that sentence to fill a blank. We can test its ability to pick out the required fact separately from its ability to compress the text.

### 9.1 Swap just the order of two sentences

> 변경 전 K742 열차의 출발 승강장은 8번이었습니다. 현재 K742 열차의 출발 승강장은 9번입니다.
>
> K742 열차의 현재 출발 승강장은 □

Before the change, train K742 was due to leave from platform 8. It’s now due to leave from platform 9. Train K742’s current departure platform is □.

We stopped typing just after the space before the blank. The model gave 8 a probability of 16.18% and 9 a probability of 43.99%. Even a rule that simply copies the last platform number would get this one right. Now set **Wording** to **Current first**. The old number, 8, is the last platform number the model sees before the question. Which bar will be longer?

{% include interactive/article-lab.html id="surprisal-order" %}

It’s still 9. The model gave 9 a probability of 56.42% and 8 a probability of 23.52%. Perhaps it just likes the number 9. To check, we reversed the change, moving the train from 9 to 8. You can try this by setting **Current platform** to **8**. This time the model favoured 8 whichever sentence came first.

![In both sentence orders, the current platform 9 has a larger share than the old platform 8.](/assets/img/posts/2026-12-14-compression/fig-91.svg){: width="920" height="490" }
_Figure 46. Each bar spans the entire vocabulary. The model favours 9 over 8 in both orders. The rightmost segment gives the combined probability of all other tokens._

For example, when the old number comes first, the unrounded probabilities of 8 and 9 sum to 60.18%. The remaining 39.82% goes to other digits and tokens that aren’t digits at all. These are next-token probabilities at the blank. We’d need a separate experiment to find out how often the model answers the question correctly in a chat.

### 9.2 Put the news in one sentence

A station announcer could easily fit the news into one sentence. Set **Current platform** back to **9** and select **From … to …**.

> K742 열차의 출발 승강장이 8번에서 9번으로 변경되었습니다.
>
> K742 열차의 현재 출발 승강장은 □

Train K742’s departure platform has changed from 8 to 9. Train K742’s current departure platform is □.

Now the model gives **72.30% to 8 and 16.13% to 9**. Reverse the change, from platform 9 to platform 8, and the model again favours the old number, this time 9. In both directions the wrong digit has an ideal code length about 2.16 bits shorter than the right one.

| Change | Old first | Current first | One sentence |
|:---|---:|---:|---:|
| 8 → 9 | +1.44 | +1.26 | −2.16 |
| 9 → 8 | +1.80 | +0.72 | −2.16 |
{: .compression-table }

Each entry is **the ideal code length of the old digit minus that of the current digit**, in bits. A positive value means the current number got the wider interval. A negative value means the old one did. A rule that always picks the most recent platform number can’t account for what happened when we swapped the two sentences. In both versions phrased as a change “from ... to ...”, the model favoured the old number. Several clues changed along with the sentence count.

Both rows give −2.16 bits because in each one-sentence example the old digit’s logit exceeded the current digit’s by exactly 1.5 nats. All six logit gaps measured in bfloat16 were multiples of 0.125 nats (about 0.18 bits). Agreement to two decimal places here gives little reason to expect a symmetric response to other changes.

![For both platform changes, the two-sentence gaps are positive and the one-sentence gaps are negative.](/assets/img/posts/2026-12-14-compression/fig-92.svg){: width="920" height="572" }
_Figure 47. The axis shows old minus current code length. On the right, a filled dot means the old number came first and an open dot means the current number came first. Combining the sentences moves both cases left of zero._

In the two-sentence version, the word `현재` (“current” or “now”) appears both in the cue before the blank and in the sentence containing the answer. Combine the sentences and that clue disappears. The Korean particles, word order and length change too. Even swapping the same two sentences takes the input from 50 tokens to 49 because of the way the tokenizer groups `변경` (“change”) with a preceding space. These six examples can’t tell us how much each clue mattered. The [code that builds the six inputs](/assets/data/compression/order.py) and the [probabilities for the two candidates](/assets/data/compression/order.json) preserve the exact wording down to the spaces.

These two tests need different answer keys. For compression we open the two packets, compare every recovered byte with its original and count the bits. For completing a sentence we hold back the answer and compare the probabilities of the candidates. The model favoured the current platform in four of the six prompts. In the other two it still gave the correct digit positive probability. With the source text in hand, the encoder could still have conveyed it exactly.

### 9.3 The two digits that matter to the passenger

That 2.16-bit difference is for a single blank after a one-sentence notice, not a difference in file sizes. The model finds 8 more predictable than 9. A passenger following that prediction would be waiting at the wrong platform.

Suppose most of each announcement is a familiar greeting, while a platform change comes along once in ten thousand announcements. A small improvement on the greeting could pay for a spectacular mistake on the crucial number and still bring down the average loss. That average is small consolation to someone who missed the train.

If everybody already knows the train leaves from platform 9, the news may carry close to zero bits of information. Getting to platform 9 matters just as much as ever. Add a hundred random digits to the bottom of the sign and we’ve greatly increased the amount of information we have to send without helping anyone catch a train. The uncertainty Shannon measured and the value we put on a message can go their separate ways.

![After the change, passengers for K742 must walk from platform 8 to platform 9.](/assets/img/posts/2026-12-14-compression/fig-93.svg){: width="920" height="590" }
_Figure 48. One changed digit sends the passenger across the station. How predictable that digit was tells us little about how much it matters._

What happened to the passenger who put down a bag at platform 8? In the 31-byte file the third announcement still says 8. In the 33-byte file it says 9. The model gave the first 9 only about two chances in ten thousand. Yet the board displayed it correctly: the station office sent a binary address inside the tiny interval the model had reserved for 9.

A good prediction lets us spend fewer bits on a familiar sentence. But only the station office knew that the platform had changed. **Lossless compression reduces the number of bits we need to send, not what the passenger gets to learn.**

## References

### Videos

3Blue1Brown, *Compression is Intelligence*

1. [How to invent entropy](https://www.youtube.com/watch?v=l6DKRf-fAAM)
2. [Cross-entropy: Compression ratios as loss functions](https://www.youtube.com/watch?v=GlYgs6v2YfU&t=197s)
3. [This algorithm changed how I think about compression](https://www.youtube.com/watch?v=qbsb9DpdZ6s&t=878s)

### Selected papers

- Claude E. Shannon (1948), [A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf).
- Claude E. Shannon (1951), [Prediction and Entropy of Printed English](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf).
- Ian H. Witten, Radford M. Neal and John G. Cleary (1987), [Arithmetic Coding for Data Compression](https://web.stanford.edu/class/ee398a/handouts/papers/WittenACM87ArithmCoding.pdf).
- Ashish Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Shmuel T. Klein and Dana Shapira (2020), [On the Randomness of Compressed Data](https://doi.org/10.3390/info11040196).
- Grégoire Delétang et al. (2023), [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668).
