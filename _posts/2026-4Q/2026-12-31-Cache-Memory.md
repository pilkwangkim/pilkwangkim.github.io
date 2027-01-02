---
title: "Cache Memory: Why Two O(n²) Algorithms Run at Different Speeds"
description: "Why does traversal order matter? Scanning a row-major array by rows lets the CPU use several values from each cache line in succession. On an Apple M4 Pro, summing a 2,048 × 2,048 array by columns took about five times as long."
date: 2026-12-31 17:00:00 +0900
published: true
categories: ["Data Structure & Algorithm"]
tags: [search-algorithms, cache-memory, algorithms, computer-architecture, cpp, python, sram]
topic: search-algorithms
lang: en
translation_key: cache-memory
math: true
interactive: cache-memory
pin: false
image:
  path: /assets/img/posts/cache-memory/cover.webp
  mobile_path: /assets/img/posts/cache-memory/cover-mobile.webp
  mobile_width: 1120
  mobile_height: 1792
  alt: "The same grayscale image scanned across its first row and down its first column. Both orders add the same 16 values to get 2,320."
  width: 2160
  height: 1215
  fit: contain
  hide_caption: true
---

Imagine writing a program that adjusts the exposure of a photograph. First you want the average brightness. In a grayscale image each pixel is a number: 0 is black, 255 is white. Add the numbers and divide by the number of pixels.

Look at the tiny image above. Going across the top gives `210, 210, 200, 200`. Going down the left gives `210, 190, 180, 170`. Finish all 16 pixels either way and the sum is 2,320. The average is 145.

If each side has $n$ pixels, both loops read $n^2$ numbers and add each one to a running total. Both are $O(n^2)$. Would you expect them to take the same time?

On a much larger array, I timed just the two ways of adding the values. On one input the column walk took **five times as long**. Counting additions misses part of the cost: the CPU needs the next number before it can add it.

## I. What happens when the CPU reads a pixel?

### 1. Two reads, one result

A program sees a rectangle of pixels. Memory stores a long sequence of bytes. If the rows are stored one after another, the next pixel to the right is right beside the current one. The pixel **below** is a whole row away. Why should that matter? A **cache** is a small, fast memory near the CPU. When the CPU asks for one value, the cache can bring in its neighbors at the same time.

You might decide to read everything by rows. But what if the calculation itself needs the pixel below? To find a horizontal edge, compare the brightness just above and below it. Call the first two rows of the same image A and B. In each column take the absolute difference: we care how much the brightness changes, not which side is brighter.

![Rows A and B from the cover, their four absolute differences, and the order of the eight input reads.](/assets/img/posts/cache-memory/00.svg)
_The first pair gives $|210-190|=20$. The next gives $|210-30|=180$. The two bright squares in the output mark a sharp change between the rows._

For four columns we read eight values to produce four differences. The program asks for `A[0], B[0], A[1], B[1], …`. Scale up to a 128-pixel-wide image. To compare **one pair of rows** we need $128\times2=256$ input reads. We don't yet know how many times the cache must fetch data.

Suppose each pixel occupies 1 byte (B). A byte has eight bits, enough to hold a brightness value from 0 through 255. Number the bytes starting at 0. These numbers are **addresses**, not brightness values.

![Two rows of 128 pixels. The second layout inserts 16 bytes between the same two rows. The same column is marked in each.](/assets/img/posts/cache-memory/01.svg)
_Follow the marked column. The upper pixel stays at address 32. The lower one moves from 160 to 176. Neither pixel moves in the photograph._

Why leave a gap? An image format may reserve extra bytes so each row starts on a convenient boundary. These unused bytes are called **padding**. The distance in bytes from the start of one row to the start of the next is its **row stride**. Here it is 128 bytes without padding, or $128+16=144$ bytes with the gap. The **width** stays the same.

```cpp
// image is an array of unsigned bytes, starting with row A.
for (int x = 0; x < width; ++x) {
    int a = image[x];
    int b = image[stride + x];
    output[x] = std::abs(a - b);
}
```

At column 32 the second read goes to $128+32=160$ or $144+32=176$. The loop never reads a padding byte. Yet changing the gap changes **which addresses** the CPU requests.

**How many times must the cache fetch data?** Count only the two input reads per column. Leave out output writes and instruction fetches. For the model, read the upper pixel first, then the lower one. The ordered list of these byte addresses is an **access trace**. With packed rows it starts `0, 128, 1, 129, …`. We replay these requests one at a time, starting with an empty cache. We fetch a group only on demand. The first row starts on a group boundary; moving its start into the middle of a group could change the counts.

- **Miss:** the requested byte isn't there. Fetch the whole group containing it from the next memory level. Here a group is 16 adjacent bytes: 0 through 15, then 16 through 31, and so on.
- **Hit:** the byte is already there. No new fetch is needed. The **hit rate** is the fraction of reads that hit.

Reading address 0 brings in the value at 1 too. But we ask for 128 **before** we ask for 1. If that second group replaces the first, we have to fetch the first group all over again. If both stay, the third read hits.

Our cache holds eight such groups, 128 bytes in all. Each group has just one permitted slot. Try 0, 8, 16 and 128 bytes of padding. Watch the two strips of pixels: how many requests change from misses to hits?

<div class="cm-lab tex2jax_ignore" data-local-editor-skip data-cm="1" lang="en"></div>

Every run has exactly 256 input reads. The table separates the ones that need a fetch from the ones the cache can answer immediately.

| Padding (B) | Stride (B) | Misses | Hits |
|---:|---:|---:|---:|
| 0 | 128 | 256 | 0 |
| 1 | 129 | 256 | 0 |
| 8 | 136 | 144 | 112 |
| 16 | 144 | 16 | 240 |
| 17 | 145 | 17 | 239 |
| 128 | 256 | 256 | 0 |

**The two counts now have different meanings.** With no padding, all 256 reads miss. Each miss fetches 16 bytes, for $256\times16=4{,}096$ bytes of traffic. With a 16-byte gap, only 16 reads miss. We fetch $16\times16=256$ bytes in total. The other 240 reads use data already in the cache.

Eight slots sound like plenty of room for two groups. Here is the catch. Number the slots from 0 to 7. Give the first group of 16 bytes to slot 0, the next group to slot 1, and so on. After slot 7, start again at slot 0.

The first 128 bytes use up one turn. So addresses 0 and 128 compete for slot 0. The second read removes the first group. Move B to 144 and it goes to slot 1 instead. Now the next read from A succeeds. A gap of 128 bytes puts B at 256, back at slot 0 again.

That explains the first three reads. It raises two questions. **Why does the CPU need a small memory with such a restrictive rule? And when two groups share a slot, how can it tell which one is there?**

### 2. The work hidden in a plus sign

The cache can save fetches, but why care about them if the CPU does the same arithmetic? When we [counted comparisons in sorting](/posts/Sorting-From-Scratch/), it was useful to treat an array access as a single operation. To time the photo filter we need to look inside that operation. Before it can subtract the two brightness values, the processor must get both of them.

The same wait occurs in the simplest example, `c = a + b`. Let A and B be the memory addresses of the input numbers and C the address for the sum. The brackets mean “the value at this address.” On a CPU with separate instructions to move data and do arithmetic, the steps might look like this:

```text
LOAD  R1, [A]
LOAD  R2, [B]
ADD   R3, R1, R2
STORE [C], R3
```

A **register** is a small storage location inside the processor that an instruction can name directly. The first two instructions, called **loads**, each request a value from a memory address, a numbered location. The **arithmetic logic unit** (ALU) then adds the contents of R1 and R2. It leaves the sum in R3. Only the **store** asks the memory system to update C.

![The two loads supply R1 and R2, the ALU produces R3 and the store sends R3 to C.](/assets/img/posts/cache-memory/02.svg)
_Follow the operands rather than the plus sign. If B arrives late, the addition has to wait even if the ALU is idle._

The CPU clock gives us a convenient unit of time: one tick is one **cycle**. Suppose four independent reads start one cycle apart, and each takes 20 cycles. If different stages of the hardware work on different reads at the same time (a **pipeline**), the results can arrive at cycles 20, 21, 22 and 23.

The wait for any one result is its **latency**, still 20 cycles here. Once the first result arrives we get one result per cycle. If each result contains 4 bytes, that's 4 bytes per cycle. The amount of data delivered per unit time is the **bandwidth**, often quoted in bytes per second.

Now walk a linked list. The address of the next node is stored in the current node. Without predicting addresses, we must wait for each result before sending the next request. Four dependent reads at the same latency take at least $4\times20=80$ cycles. This is why fetching data early helps some programs far more than others.

<details markdown="1">
<summary>Does each line in the program really cost one instruction?</summary>

No. A compiler can keep the sum in a register, remove work whose result is unused, or combine several operations into one vector instruction. A processor can start independent instructions while an older one waits. A store may enter a buffer long before a lower memory level receives it. The four instructions specify which values depend on which, not four consecutive cycles.

A trace counts requests in a specified order. A timer measures the result of all those scheduling decisions as well.

</details>

### 3. Why do we need both fast and slow memory?

One way to shorten that wait is to keep a copy close to the CPU. But why a copy? Why not put all of main memory there? Start with the physical cost of storing one bit, a choice between 0 and 1. A **cell** is the circuit that holds that bit. Two common cell designs make different trade-offs.

A **static RAM** (SRAM) cell can store a bit in a pair of circuits called inverters. Each produces the opposite logic level of its input. Connect them in a loop and the state with one output high and the other low reinforces itself as long as the cell has power. Reverse both levels and we have the other stable state. A common design uses four transistors for the inverters and two more to connect them to the read and write wires.

A **dynamic RAM** (DRAM) cell can instead store charge on a capacitor, a component that holds electric charge, and use a single transistor for access. When selected, the capacitor shares charge with a wire. A sensing circuit (sense amplifier) detects the small voltage change and restores the value. Charge also leaks away over time, so the memory periodically refreshes the cells.

![A six-transistor cell with two cross-coupled inverters and two access devices above a single access device connected to a storage capacitor.](/assets/img/posts/cache-memory/03.svg)
_The wordline controls access in both cells. With access disabled, one remembers through feedback, the other through stored charge. The bitlines carry data._

In the diagram WL is the wordline. BL and BLB are the two SRAM bitlines; Q and QB hold opposite logic levels. WL is low here, so the access transistors are off. During a read, raising WL connects the cell to the bitlines. The transistor symbols act as switches. You need only one observation for the cache question: each SRAM bit here uses considerably more circuitry.

The compact DRAM cell makes it economical to store lots of bits. Small on-chip SRAM arrays make fast access practical. Making one enormous SRAM would also mean selecting among many rows, driving long wires and sensing the selected values. Dividing it into smaller, independently selectable arrays called **banks** helps, but then the chip needs paths to those banks. The bit cell alone doesn't set the access time. [SRAM circuit details](https://pages.hmc.edu/harris/class/e158/01/lect11.pdf), [Cornell on the memory hierarchy](https://www.cs.cornell.edu/courses/cs3410/2025sp/notes/caches.html).

A common compromise is a **memory hierarchy**. On a load, first try a small first-level data cache, L1. A miss can be served by a larger L2 cache, then perhaps L3. Only requests that go beyond those caches need to reach another source such as DRAM. A miss in L1 is **not** a trip to DRAM by definition.

![Two CPU cores, each with its own first and second levels, share a larger third level connected to main memory through a memory controller.](/assets/img/posts/cache-memory/04.svg)
_A core executes instructions. Here each core has its own L1 and L2; they share L3. The memory controller directs reads and writes to DRAM. Other chips divide these levels differently._

The [camera in Memory Repair](/posts/Memory-Repair/) had a line buffer, a dedicated memory for one image row. Its designer knew what to keep. A CPU cache serves programs it has never seen. How can it make a useful choice?

## II. Finding 1 byte in a cache line

### 4. What will the program ask for next?

Return to the four pixels across the top of the photograph. We read `210, 210, 200, 200`. Suppose the exposure control replaces each brightness value using a small lookup table. In this example `tone[210]` is 230 and `tone[200]` is 220. For each pixel the code does two reads: one from the image, one from the table.

| Pixel | Image read | Table read | Output |
|---:|:---|:---|---:|
| 0 | A[0] | tone[210] | 230 |
| 1 | A[1] | tone[210] | 230 |
| 2 | A[2] | tone[200] | 220 |
| 3 | A[3] | tone[200] | 220 |

Look at the first two rows. The input pixels have the same brightness, but **different addresses**. The table lookup, on the other hand, goes back to the **very same address**.

Both reads for the second pixel can hit, for different reasons. The distinction matters because a cache recognizes addresses, not matching brightness values.

- **Temporal locality.** Ask for an entry in the table. If we keep it and the program asks for that entry again soon, we can reuse it.
- **Spatial locality.** Ask for a pixel. Bring a few neighbors along. The next request might be for one of those neighbors even if we never touch the original pixel again.

An array index is often enough to spot which kind of reuse is possible. Each line below is a **separate** choice for the body of a loop over `i = 0, 1, 2, …`. Assume each access is in bounds. Read the part to the right of the addition sign.

```cpp
sum += A[i];        // walk to the next element
sum += A[16 * i];   // skip fifteen elements
sum += A[index[i]]; // another array chooses the element
```

The first choice reads elements 0, 1, 2 in succession. The second reads 0, 16, 32. Those are element numbers; to get the distance in bytes we still need each element's size. In the last example `index` itself is read sequentially. The accesses to `A` could be scattered. Conversely, if most entries of `index` point to the same few elements, an irregular pattern can have excellent temporal locality. [MIT, The Memory Hierarchy](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/pages/c14/c14s1/)

<div class="cm-lab tex2jax_ignore" data-local-editor-skip data-cm="2" lang="en"></div>

In this experiment the numbers on the grid are **byte addresses**, not values. Each row is a group of 8 bytes. Only four groups fit. In Sequential, the first read of each group misses and the next seven hit. Reverse starts at the other end of a group and gets exactly the same benefit: 8 misses in 64 reads.

Choose Stride. The first eight addresses are `0, 8, 16, 24, 32, 40, 48, 56`. When we finally ask for 1, the group containing 0 has been replaced. The same happens on every return, giving 64 misses. Repeat uses just the first group over and over. How many misses do you expect before pressing Last?

### 5. I asked for byte 37. Why did I get its neighbors?

The order matters because the neighbors came along on the first read. Which neighbors? If I ask for a byte, the cache doesn't start a new group at that byte. It uses fixed boundaries, like pages in a book. Opening the book at a word also gives you the earlier words on that page.

Call a fixed-size aligned region of memory a **block**. A **cache line** is a slot that can hold a block along with information identifying it. People also call the block itself a line. A **fill** brings a block into the cache. Sizes vary; a processor with 64-byte lines can fetch dozens of neighbors for a one-byte load. Let's work with just 16 bytes per line.

Return to the camera's 16-byte groups, numbered from 0. The first block covers 0 through 15, the second 16 through 31. Byte 37 is five bytes past the start of the next block:

$$
37=2\times16+5.
$$

![The memory range 32 through 47 is copied into one line. Byte 37 is highlighted in the sixth position.](/assets/img/posts/cache-memory/05.svg)
_Block 2 starts at 32. Offset 0 is the first byte, so offset 5 is the sixth. The fill doesn't start at the requested byte._

Divide 37 by 16. The whole-number quotient, 2, counts how many complete blocks we skipped. We're in block 2. The remainder, 5, tells us how many bytes past the beginning of this block to look. That distance is the **offset**. You'll see the remainder written $37\bmod16=5$ or `37 % 16`.

Now ask for 38, 39 and 40. If the line is still there, all three hit. Someone scanning one row probably wants the whole block. Someone picking a single byte out of every hundred might pay to move data they'll never use.

**Try it on paper.** With an empty cache and no replacements, how many fills does the sequence `14, 15, 16, 17, 18, 31, 32` need?

<details markdown="1">
<summary>Answer, and how to count blocks without listing them</summary>

Three. Addresses 14 and 15 use block 0. The next four requests end at address 31, all in block 1. Address 32 starts block 2.

Suppose $N$ consecutive elements of $e$ bytes each start at address $a_0$, with no gaps. Let $B$ be the line size in bytes. An aligned start needs $\lceil Ne/B\rceil$ distinct blocks. The ceiling means round up, since even a partially used block counts.

At an unaligned start the first $a_0\bmod B$ bytes of the first block aren't ours. Include that prefix before rounding up. For $N>0$ the count is

$$
\left\lceil\frac{(a_0\bmod B)+Ne}{B}\right\rceil.
$$

For instance, 16 contiguous bytes starting at 32 fit in one block. Start at 33 instead and the last byte sits at 48. We need two blocks. This counts **distinct blocks**, not how many times we might have to bring them back.

</details>

### 6. A slot number isn't an address

Our cache holds eight lines. Suppose we number them 0 through 7 and deal memory blocks out in order, starting over at 0 whenever we run out of lines. Block 2 goes in slot 2. So do blocks 10 and 18. Each block has exactly one possible home. This is a **direct-mapped cache**.

That restriction buys us something: we can jump straight to slot 2 without searching the other seven. But suppose we read 73 from that slot. Could we tell whether it came from block 2 or block 10? Both could contain 73. Checking main memory for the answer would defeat the point.

Divide the block number by 8. The remainder gives the slot, or **index**. The quotient tells us which group of eight it came from. Store that quotient with the data as the **tag**. Together they recover the entire block number. Also keep a **valid bit**: an empty slot with a tag that happens to be 0 mustn't return data.

Work it out for a second address, 165. The first division tells us **what to fetch**: $165=10\times16+5$, so we need block 10 at offset 5. The second tells us **where to look and what to check**: $10=1\times8+2$, so look in slot 2 for tag 1.

| Address | Block | Index | Tag | Offset |
|---:|---:|---:|---:|---:|
| 37 | 2 | 2 | 0 | 5 |
| 38 | 2 | 2 | 0 | 6 |
| 165 | 10 | 2 | 1 | 5 |

Compare the first two rows: one fill can serve both. Compare the first and last: same slot and offset, different blocks. Even if the numbers stored in the two bytes happened to agree, using the wrong copy would be a mistake.

![Address 37 split into a nine-bit tag, three-bit index and four-bit offset. At index 2 the valid tag matches and the selector takes byte 5.](/assets/img/posts/cache-memory/06.svg)
_After the first fill, tag 0 and index 2 identify block 2. Reading the original address again now hits. So does a request for byte 38, which selects the next byte of that same line._

The address is just a number. In binary, each digit represents a power of two. A four-digit suffix has 16 possible values, exactly the possible offsets. The next three digits give eight possible indices. With 16 address bits we have nine bits left for the tag.

```text
byte         tag    index   offset
 37    000000000     010     0101
 38    000000000     010     0110
165    000000001     010     0101
```

Hexadecimal (base 16) gives a shorter spelling: one digit per four bits. The digits after 9 are A through F. For example `0x25` means $2\times16+5=37$. The prefix tells us that we're reading base 16.

<div class="cm-lab tex2jax_ignore" data-local-editor-skip data-cm="3" lang="en"></div>

Select 37 and issue a read. Next read 38, then 165, then 37 again. Watch the tag in slot 2 before and after each read. The last address has the same offset as 165. Would it be safe to use the byte already there?

After 37 and 38 we have a miss followed by a hit. The request for 165 replaces the entire group, not just one byte. So 37 misses again. The diagram above shows the cache **after** the first fill. The lab starts **before** it: a tag of 0 with the valid bit off is not a hit.

<details markdown="1">
<summary>The general address calculation and its inverse</summary>

Let $C$ be the number of data bytes in the cache, excluding tags. Each line holds $B$ bytes, giving $L=C/B$ lines. For address $a$, first find the block number $b$ and offset $o$, then the index $i$ and tag $t$. The floor brackets mean to round down:

$$
b=\lfloor a/B\rfloor,\qquad o=a\bmod B,
$$

$$
i=b\bmod L,\qquad t=\lfloor b/L\rfloor.
$$

We can put the address back together: $a=(tL+i)B+o$. For 165 we get $(1\times8+2)16+5=165$. Division by a power of 2 just removes low binary digits; the remainder consists of the removed digits. That's why a circuit can use wires from the address directly. If the divisor is not a power of 2, a simple bit split would not give the same result.

```python
def fields(address, capacity=128, line_size=16):
    block, offset = divmod(address, line_size)
    tag, index = divmod(block, capacity // line_size)
    return tag, index, offset

assert fields(37) == (0, 2, 5)
assert fields(165) == (1, 2, 5)
```

The [MIT cache lab](https://computationstructures.org/exercises/caches/lab.html) uses the same address decomposition with different parameters. Here we work with one flat address space. Translating a program's virtual addresses to physical addresses is a separate problem.

</details>

## III. Seven empty slots and nowhere to put a byte

### 7. Why exactly 16 bytes of padding?

We can now explain the padding experiment without knowing a single brightness value. For each read, the index selects a slot, the tag identifies the required block and the offset selects the pixel inside it.

The first row starts at 0 and the next at 128. On the first request, the cache puts the entire first block of A into slot 0. The next fifteen pixels of A arrived in the same transfer. What could go wrong?

| Request | Address | Block | Index | Tag |
|:--|--:|--:|--:|--:|
| A[0] | 0 | 0 | 0 | 0 |
| B[0] | 128 | 8 | 0 | 1 |
| A[1] | 1 | 0 | 0 | 0 |
| B[1] | 129 | 8 | 0 | 1 |

B's first block has only one legal home. It **evicts** A's block, removing it to make space. By the time we ask for the next pixel of A, we've lost all fifteen. The next fill throws out B, and the process repeats. Repeatedly replacing data we're about to need is called **thrashing**.

![Four alternating reads target one slot with no padding. Moving the second row by one block lets the two blocks remain in separate slots.](/assets/img/posts/cache-memory/07.svg)
_At the first conflict seven slots are empty. Buying space and being able to use that space are two different things._

Step through the first four requests with two rows, 1 way and no padding. One **way** means one possible slot per index. Next add 16 bytes and replay the same four requests. Which two fills have disappeared?

<div class="cm-lab tex2jax_ignore" data-local-editor-skip data-cm="4" lang="en"></div>

The new starting address of B is 144. Its block number is 9, so its index is $9\bmod8=1$. For the first sixteen columns the cache needs only two fills. The next sixteen columns need two more. An old block of B can be evicted by a new block of A, but now that happens **after the last use** of the old pixels. The same two fills serve each group of sixteen columns, so all eight groups cost $8\times2=16$ fills.

These 16 are unavoidable in our empty cache: the image occupies 16 distinct blocks and nothing fetches a block ahead of the first request. We have reached the best possible count for this layout. Adding another byte shifts B off the boundary, so it spans nine blocks instead of eight. That's the extra miss at stride 145.

Why did padding by 128 bytes send the count back to 256? B then starts at block 16. Its index is 0 again. A separation of one whole cache capacity repeats the mapping.

<details markdown="1">
<summary>With 8 bytes of padding, why do we get 144 misses?</summary>

B now starts at 136, halfway through block 8. For columns 0 through 7, blocks 0 and 8 take turns in the same slot. All 16 requests miss. At column 8, A must come back once more, but B has crossed into block 9. Those two fills finally coexist. Columns 9 through 15 hit. The pattern repeats eight times, giving $8(16+2)=144$ misses. With just one byte of padding the truce comes only on the final column of each group, too late for any hits.

</details>

<details markdown="1">
<summary>Why does a greatest common divisor predict the pattern?</summary>

Read the first byte of each of many rows. If the stride is an integer $d$ blocks, every step advances $d$ indices, wrapping around after $S$ possible indices. Starting at $i_0$, row $k$ uses

$$
i_k=(i_0+kd)\bmod S.
$$

We return to the start when $kd$ is divisible by $S$. Let $g=\gcd(S,d)$. Write $d=gd'$ and $S=gS'$. Then $kd'$ must be divisible by $S'$. Since $d'$ and $S'$ have no common factor, the smallest positive solution is $k=S'$. The number of distinct indices before repetition is therefore

$$
\boxed{S/\gcd(S,d)}.
$$

With eight indices, steps of 8, 9 and 10 blocks visit one, eight and four different indices, respectively. Try writing out the last sequence: `0, 2, 4, 6, 0`. This is a count of indices, **not** a formula for misses. We still need the order of reuse and the number of slots per index. For nonintegral block strides, carry the byte offset along instead of rounding $d$.

</details>

### 8. Give each block a choice

If only two blocks are fighting, why not let them both stay? Group slots into **sets**. A block has a single assigned set but may occupy any slot, or way, in that set. A **2-way set-associative cache** has two slots per set. On a lookup both are candidates.

Keep eight slots. Pairing them leaves four sets, so we must recompute the index. We cannot simply add a second slot to each of the original eight indices and call it the same amount of storage.

![For memory block 9 the possible locations expand from one slot to two slots in set 1 to any of eight slots.](/assets/img/posts/cache-memory/08.svg)
_Count all the slots in each drawing. What changes is the set of possible homes for one block._

| Organization | Sets | Ways | Slots |
|:--|--:|--:|--:|
| Direct-mapped | 8 | 1 | 8 |
| Two-way | 4 | 2 | 8 |
| Four-way | 2 | 4 | 8 |
| Fully associative | 1 | 8 | 8 |

For example, take a block numbered 9. With eight sets, $9=1\times8+1$ puts it in set 1 with tag 1. With four sets, $9=2\times4+1$ puts it in set 1 with tag 2. Same block, different label: the tag counts how many times we went round the sets.

The formula is just a way to count slots. Let $C$ be the data capacity in bytes, $B$ the bytes per line, and $W$ the number of ways. Each set holds $BW$ bytes. Divide capacity by that amount to get the number of sets $S$. For byte address $a$, drop the partial line to get the block number. Its remainder on division by $S$ gives the set index $i$:

$$
S=\frac{C}{BW},\qquad i=\lfloor a/B\rfloor\bmod S.
$$

The tag is now the block number divided by $S$, rounded down. With one set the index carries no information. The tag must identify the entire block. That's called a **fully associative** cache.

Go back to Lab 04. Reset it and leave padding at 0. Pick 2 ways. Blocks 0 and 8 still have the same index, but the set has two places. The first two reads miss, and the next thirty hit. After sixteen columns the same thing happens in the next set.

Now change **only** the row count to three. Think of a filter that also needs the row below B. Call it C; it begins at address 256. Its first block is 16. The first three requests are now for blocks 0, 8 and 16, all in the same set. Filling an empty slot is easy. What should we do when there is no empty slot?

As a first attempt, remove whichever block has gone the longest without a read. The last column here shows the set in order of use, oldest first. It is **not** a renumbering of the physical slots.

| Read | Block | Removed | Oldest to newest |
|---:|---:|:---:|:---|
| A[0] | 0 | none | 0 |
| B[0] | 8 | none | 0, 8 |
| C[0] | 16 | 0 | 8, 16 |
| A[1] | 0 | 8 | 16, 0 |
| B[1] | 8 | 16 | 0, 8 |
| C[1] | 16 | 0 | 8, 16 |

Compare the third and sixth rows. Same two blocks, same order, same request coming next. The cycle repeats until we cross a block boundary. Each new group of columns starts the pattern again with three new blocks.

| Rows | Direct | 2-way | 4-way |
|:--|--:|--:|--:|
| 2 | 256 | 16 | 16 |
| 3 | 384 | 384 | 24 |

These are **miss counts**. We read one byte from each row at a given column before moving to the next column. The three-row run has 384 requests, not 256. Can you get down to 24 misses without buying any more ways? Try the padding that helped with two rows.

With a 16-byte gap the three rows start at blocks 0, 9 and 18. In a two-way cache their set indices are 0, 1 and 2. They no longer evict each other. The $3\times8=24$ distinct blocks each need only one fill. But if the row layout is fixed, could a better choice of what to evict have saved some misses?

<details markdown="1">
<summary>Where does the extra tag bit come from?</summary>

Let $m$ be the address width. If both line size and set count are powers of 2, the numbers of offset, index and tag bits are

$$
b_o=\log_2 B,\qquad b_i=\log_2 S,
$$

$$
b_t=m-b_o-b_i.
$$

For our 16-bit address, pairing slots cuts the index from three bits to two. The tag grows from nine bits to ten. We still need to distinguish addresses that differ in the bit the index no longer uses. A fixed data capacity does not imply a fixed hardware cost.

</details>

### 9. Which block would you throw out?

In the three-row example, suppose we evict B instead of A the first time we read C. The next request for A is now a hit. We haven't gained a slot. We simply chose a different **replacement policy**, a rule for deciding what to evict.

To compare rules, focus on a single set. Give it three slots this time so three possible choices really are different. Each letter below names a **block**, not a byte or an entire image row. A hit uses the copy already there. On a miss we must load the requested block, using a free slot if there is one.

```text
A B C A D B A C D
```

By the time D arrives, A, B and C are all present. Your last request was a hit on A. You have to make room for D. In general the CPU cannot see the rest of the sequence. Knowing only the requests so far, which block would you evict?

- **First in, first out (FIFO)** evicts A. It arrived first. Using it again did not change its arrival time.
- **Least recently used (LRU)** evicts B. Using A again made it the most recent, leaving B as the oldest by *last use*.
- **Random** picks a victim without consulting either history. A fixed random seed lets us replay the same choices.
- **Optimal offline replacement (MIN)**, called OPT in the notebook, can see the future. It evicts C because B and A are both needed sooner. Something never used again is the best possible victim.

![Three residents before D arrives. Arrival order, last use and next use point to three different victims.](/assets/img/posts/cache-memory/09.svg)
_All three policies have seen the same four requests. The second request for A changes the LRU order but not the FIFO order._

If recently used blocks are likely to be requested again soon, LRU looks promising: it keeps A, the block we just reused. But keeping A means evicting B. Compare what each cache still holds when the request after D arrives.

<div class="cm-lab tex2jax_ignore" data-local-editor-skip data-cm="5" lang="en"></div>

Try playing without looking ahead, then with the future visible. Count misses, including the first three fills. For this trace FIFO needs 5 fills, LRU needs 7 and MIN needs 5. **FIFO ties the optimum even though it made a different first choice.** There can be more than one optimal plan.

Why did LRU lose? It evicts B for D, then immediately needs B again. Bringing B back evicts C. The next A hits, but reloading C now evicts D, just before the final request for D. After the first four distinct blocks, LRU has three more misses (B, C and D); FIFO has just one (A).

Why can't we do better than five misses? There are only four distinct blocks, A, B, C and D. Starting empty, we miss the first time we read each one. But to load D into three occupied slots we must evict A, B or C. The next three requests are B, A and C. Whichever block we evict, we will miss at least once more.

FIFO reaches that lower bound of five misses: it removes A for D, then B for A, leaving C and D in place. That's a proof for this sequence. Proving that MIN works for **any** sequence takes a different argument.

<details markdown="1">
<summary>How to implement LRU, and why a chip might use something cheaper</summary>

In software we can keep a dictionary from block number to a node in a doubly linked list. On a hit, unlink that node and move it to the recent end. On a miss in a full set, remove the oldest node at the opposite end. A hash lookup takes expected constant time; once we have the node, changing its neighbors takes constant time. Python's ordered dictionary provides the operations directly.

```python
from collections import OrderedDict

def lru_misses(trace, slots):
    assert slots > 0
    resident = OrderedDict()
    misses = 0
    for block in trace:
        if block in resident:
            resident.move_to_end(block)
        else:
            misses += 1
            if len(resident) == slots:
                resident.popitem(last=False)
            resident[block] = None
    return misses

assert lru_misses("ABCADBACD", 3) == 7
```

For a 2-way hardware set, one bit can say which of the two valid residents to replace next. Exact LRU with many ways has to distinguish many more orders. One approximate alternative is [**tree pseudo-LRU**](https://chess.eecs.berkeley.edu/pubs/845/plru.pdf#page=3). Give each fork a bit pointing toward a candidate for replacement. On an access, point each fork along the path *away* from the way just used.

```text
            next victim
              /     \
           0,1       2,3
           / \       / \
          0   1     2   3
```

Touch way 0 and the top fork points right; the left fork points to 1. The right fork retains its old choice. Three bits suffice for this 4-way tree, but they cannot distinguish all $4!=24$ possible orders. A chip need not maintain a software list on every access.

</details>

<details markdown="1">
<summary>Why looking farthest ahead really is optimal</summary>

Assume equal-size blocks, one slot per block, no prefetching, mandatory insertion on a miss, and equal cost per miss. We are minimizing the **number of fills**, not the bytes written back.

Take an optimal plan that agrees with MIN up to a full-cache miss. Suppose MIN would evict X, but the plan evicts Y. Change the plan to evict X instead. The new cache has Y where the old plan has X. Since X is needed no sooner than Y, we can imitate all the old decisions up to the next request for Y. If the old plan evicts X first, evict Y instead and the caches agree.

Otherwise the old plan misses on Y while the new one hits. We have saved a miss. If the old plan discards X to load Y, the caches now agree. If it discards another block Z, our cache has Z where the old one has X.

Continue imitating. On a shared miss, evict the same block or swap out our differing block if the old plan evicts its counterpart. On an old-only miss our lead grows or the caches agree. On a new-only miss, load the missing block and evict our differing one. That spends one saved miss and makes the caches identical. If neither differing block is requested again, the difference never costs us anything.

We have an equally good plan agreeing with MIN one decision longer. Repeat until the plans agree everywhere. This is an **exchange argument**. [Kleinberg and Tardos, optimal caching](https://www.cs.princeton.edu/~wayne/kleinberg-tardos/pdf/04GreedyAlgorithmsI.pdf#page=48)

</details>

<details markdown="1">
<summary>Can adding a slot make things worse?</summary>

An extra slot lets us postpone the first eviction. If every block in the smaller cache were still present in the larger one, every hit would stay a hit. But reloading a block puts it at the back of the FIFO queue. If a request hits in the larger cache but forces a reload in the smaller one, the smaller cache may now keep that block longer.

Try FIFO on `1 2 3 4 1 2 5 1 2 3 4 5`. Three slots give 9 misses. Four give 10. This is [Bélády's anomaly](https://research.ibm.com/publications/an-anomaly-in-space-time-characteristics-of-certain-programs-running-in-a-paging-machine). The original example concerns pages, but the same replacement rules apply to a single cache set.

Pause just after loading 5 for the first time. In three slots, 1 and 2 had to be reloaded and are still present. In four slots, both were hits, so 1 was still the oldest and was evicted for 5. The next request for 1 hits only in the smaller cache.

Under fully associative LRU, the contents of a smaller cache are always a subset of those of a larger one starting empty on the same trace. Both keep a prefix of the same list of distinct blocks ordered by most recent use. A hit in the smaller one must be a hit in the larger one. That **stack property** rules out this anomaly. It doesn't tell us what happens when we change the mapping or the trace.

</details>

### 10. Would a bigger cache have helped?

In Lab 05, four of the five FIFO misses occurred on the first read of each block. The fifth was a return to a block we had to evict because four blocks shared three slots. LRU incurred two more misses through its choice of victims. A tool that reports one miss count cannot tell us whether adding storage is a good fix.

For the camera, ask a counterfactual: if each block could use **any** slot, would the value still have been there? We can answer by running a second cache alongside the first. Keep its capacity and line size the same, remove the placement restriction and use LRU for replacement. We call that the **reference cache**.

For a hand calculation, give both caches just two slots. In the direct-mapped one even block numbers go to the first slot and odd ones to the second. In the reference either slot works. Send every request to both caches, even when the first cache hits. The numbers in the diagram are block numbers.

![Two two-line caches receive blocks 0, 2, 0, 1, 2 in order. Only the reference cache still has block 0 for the third request.](/assets/img/posts/cache-memory/10.svg)
_When block 2 arrives, it evicts block 0 in the direct-mapped cache above. The reference below can keep both. After the next reads of 0 and 1, even the reference has lost block 2. The bottom row classifies misses in the **direct-mapped** cache._

Keep a set of all blocks we've seen. For each miss in the direct-mapped cache, ask two questions:

1. Is this the first request for the block? If so, count a **compulsory miss**. The first requests for 0, 2 and 1 qualify.
2. Otherwise, did the reference hit? If it did, count a **conflict miss**. That's the return to 0. If even the reference missed, count a **capacity miss**. That's the final request for 2: two other distinct blocks have been used since we last touched it.

This is the **three Cs** classification with a specified reference. In the figure, each miss in the reference was also a miss in the direct-mapped cache. Subtracting the totals would give exactly the conflict count. Does that shortcut always work?

Empty the same two caches and read blocks 1, 0, 2, then 1. Blocks 0 and 2 fight over the even slot, so the odd slot still holds 1. The reference used both slots for the two most recent blocks and lost 1. That last request is a hit in the direct-mapped cache and a miss in the reference. Subtracting totals would count this as a negative conflict! We have to classify each miss where it occurs. [Cache organizations and misses](https://www.cs.virginia.edu/~cr4bd/3130/S2026/readings/cache.html) [Classifying individual misses with a fully associative LRU reference](https://robotics.shanghaitech.edu.cn/courses/ca/22s/discussions/discussion10.pdf#page=12)

Back at the camera, two rows contain 256 bytes, twice our cache capacity. Yet a fully associative eight-line LRU cache needs only the first 16 fills. At any one time the loop is revisiting just two blocks. That small group in active use is its **working set** on this time scale. The other 240 misses with no padding were conflicts. Calling them all capacity misses because the image is bigger than the cache would lead us to the wrong repair.

That gives us a practical test. A first visit can't benefit from keeping yesterday's copy longer if no copy has ever been made. A conflict suggests changing which addresses share a set, as padding did. If even the reference loses the block, try using it again sooner or reducing how much unrelated data you touch before returning to it.

## IV. A cache is a circuit

### 11. What does a hit cost in hardware?

The reference cache looks attractive. Why not build it? To see the cost, start with a smaller step: turn the camera's eight slots into four sets of two ways. The camera still asks for a single byte. What extra work does the chip have to do, even on a hit?

Try address 37 again. Dividing by 16 gives block 2, offset 5. Dividing that block number by 4 gives tag 0 and set 2. That tells us which **pair** of slots to inspect, but it does not tell us which member of the pair to use.

In a typical parallel two-way lookup, the index goes to a **decoder** that selects one row in each way. The **data arrays** produce candidate lines. The **tag arrays** supply the two stored tags and their valid bits. Both tags go to equality comparators. A comparator checks one candidate against the requested tag.

![One index addresses two ways. Each stored tag is compared with the request, gated by its valid bit, and the resulting hit signals select the data.](/assets/img/posts/cache-memory/11.svg)
_Address 37 hits in way 1: both lines are valid but only tag 0 matches. Set both valid bits to 0 without touching the stored tags. Would either way still hit?_

Here eight slots form four sets of two ways. In set 2, tag 3 names block 14 (bytes 224 through 239), whereas tag 0 names block 2 (bytes 32 through 47). The same offset of 5 would pick address 229 in one and 37 in the other.

Read the wires as two yes-or-no questions. Is the slot in use? If so, is it the right block? Way 0 answers yes, then no. Way 1 answers yes to both. If we clear both valid bits, neither candidate qualifies, even though all the stored numbers still look the same.

For way $w$, let $v_w$ be the valid bit and $T_w$ its stored tag. A comparison in parentheses is true or false. The symbol $\land$ means both conditions must hold:

$$
h_w=v_w\land(T_w=T_{\rm request}).
$$

A hit requires at least one match. The symbol $\lor$ means “or”:

$$
H=h_0\lor h_1.
$$

A **multiplexer**, or mux, is a circuit that selects one input. The matching way supplies the data, and the offset selects the requested byte. In normal operation at most one way holds a valid copy of this block in the set. On a miss the controller requests a fill instead. [MIT cache implementation](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/pages/c14/c14s1/)

Why not make every cache fully associative? If we want one parallel lookup we must compare the requested identity against every candidate. More candidates can mean more comparators, longer wires and more data to select from. A **content-addressable memory** (CAM) finds entries by comparing their contents with a search key. It is one possible way to match many tags, not free storage. A different organization might read the tags first, then activate only the matching data way. That can save energy but puts two operations in sequence.

<details markdown="1">
<summary>How many bits does a 32 KiB cache actually store?</summary>

Use 64-byte lines, 8 ways and 32-bit physical addresses. A KiB is 1,024 bytes. We have $32768/64=512$ lines in $512/8=64$ sets. Offset and index each need six bits. The remaining $32-6-6=20$ bits identify the tag.

Suppose each line also needs a valid bit and a bit indicating a pending update, called the **dirty bit**. Just these fields require

$$
512(20+1+1)=11{,}264\ \text{bits}.
$$

That's 1,408 bytes **beyond** the advertised data capacity. We haven't counted replacement state or any error protection. The [spare rows and ECC](/posts/Memory-Repair/) that help keep arrays reliable have their own costs. Nor does a bit count tell us the area of the comparators, decoders or routing.

</details>

### 12. Where is the latest value?

While reading the pixels we could always throw away a cached copy. There was another copy below it. Now consider the line `output[x] = std::abs(a - b)` in the original loop. After a **store**, the copy in the cache might be the only place holding the new result. Removing that line without saving the result would change what the program computes.

To see exactly what must be saved, follow a single byte. Here the letter A names one address, not the image row. Suppose a memory location A contains 0 and its cache line is already present. The CPU stores 10 there, then 20, then 30. If it immediately loads A, it must get 30 in our single-processor example. Does the next level also have to receive all three writes?

**Write-through** sends an update down on every store. We can queue pending writes in a temporary **buffer** so the processor needn't wait for each one. **Write-back** changes the cached value and sets a **dirty bit** on the line. Think of it as a note: save this copy before throwing it out. The next level can still hold 0. When this cache evicts the dirty line, it must preserve the changes, normally by sending the updated line down before reusing the slot.

![Stores of 10, 20 and 30 to a resident location A propagate individually with write-through but update the lower level on eviction with write-back.](/assets/img/posts/cache-memory/12.svg)
_With either policy, the CPU reads 30 after the third store. What changes is when the next level receives the update._

There's another decision, independent of the first. What if the write **misses**? With **write-allocate**, the cache makes space for the block. Our model fetches the old line so a one-byte change doesn't destroy the other bytes. With **no-write-allocate**, the write goes to the next level without installing the missing line here. A later read can still bring the line in. [Write policy examples](https://www.cs.virginia.edu/~cr4bd/3130/S2026/readings/cache.html)

<div class="cm-lab tex2jax_ignore" data-local-editor-skip data-cm="6" lang="en"></div>

Unlike the drawing, this lab **starts empty**. There is one slot for one 16-byte line. A, B and C occupy distinct blocks. Each R reads a byte; each W replaces a byte. The highlighted operation has just finished.

The default view shows the cache just after writing 10, 20 and 30 to A, with **Write-back** and **Write-allocate** selected. Where is 30? Choose **Step** to read B. Which value must travel down before B can take A's place? Step through the remaining reads of C and A.

<details markdown="1">
<summary>Count the payload bytes on the link to the next level</summary>

Count each one-byte forwarded store as one byte and each fill or dirty eviction as 16. Ignore protocol overhead, combining stores and any minimum bus transaction size.

| Store policy | Allocate? | Read (B) | Write (B) |
|:--|:--|--:|--:|
| Write-back | Yes | 64 | 16 |
| Write-through | Yes | 64 | 3 |
| Either | No | 48 | 3 |

With allocation, the first write fills A; the other two hit. B, C and A add three more fills. Write-back sends one line, write-through three individual bytes. **Fewer write transactions can mean more payload bytes.** Without allocation all three stores miss and bypass the cache. Only the three reads allocate lines. If we had loaded A *before* the stores, no-write-allocate would not have forced the stores to bypass a resident line.

The bars add reads and writes. To match them to the table, compare $64+16=80$ bytes with $64+3=67$ bytes. Without allocation both policies send $48+3=51$ bytes here. This comparison stops after the final read.

</details>

<details markdown="1">
<summary>What if another core reads the same address?</summary>

Now put a second core in the drawing. It might have its own old copy of A. Even sending every store down wouldn't by itself make that copy disappear. Keeping multiple cached copies of a location consistent is the job of **cache coherence**. The traffic we just counted assumes a single requester; it doesn't include messages between cores.

</details>

## V. From misses to time

### 13. Is a 99% hit rate good enough?

The cache model lets us count two things: how often a request misses and how many bytes cross the link. Neither is a time. For a first estimate, return to reads alone, count cycles and assume we must finish one request before starting the next.

If nearly every request hits, we might expect the average wait to be close to the hit time. That depends on how much waiting the few misses add.

A small cache answers a hit in one clock cycle. A miss spends that same cycle discovering the miss and then takes another 100 cycles. How many cycles do 100 requests take when just one misses?

$$
99\times1+1\times101=200.
$$

The average is two cycles. The last 1% of requests doubled the average. Let $T_{\rm hit}$ be the time for the initial lookup, $m$ the fraction of misses, and $P$ the **additional** miss penalty. Weighting the two cases gives the average memory access time:

$$
\begin{aligned}
\mathrm{AMAT}&=(1-m)T_{\rm hit}\\
  &\quad+m(T_{\rm hit}+P)\\
  &=T_{\rm hit}+mP.
\end{aligned}
$$

A second design cuts the miss rate to 0.5% but needs two cycles on every lookup. Its average is $2+0.005\times100=2.5$ cycles. The *higher* hit rate lost. A larger tag search might be worth paying for, but not at any price.

The camera's 256 reads make this difference concrete. Suppose **only for this calculation** that the first design's times apply to the camera. Both layouts pay for 256 lookups. With no padding, all 256 reads incur the extra wait. With 16 bytes of padding between rows, only 16 do.

$$
\begin{aligned}
256+256\times100&=25{,}856,\\
256+16\times100&=1{,}856.
\end{aligned}
$$

The fetch count dropped by a factor of sixteen, but the total cycle count dropped by less. A hit isn't free.

**Where does the penalty come from?** In the example above we assigned a fixed cost to every miss. In a hierarchy some requests stop at L2 while others travel farther. Now consider a different workload with the following counts.

![A thousand requests enter L1. Nine hundred hit. Of the hundred sent to L2, eighty hit and twenty go on to memory.](/assets/img/posts/cache-memory/13.svg)
_Of the 100 requests L2 sees, 20 miss. Of the original 1,000 requests, 20 reach memory. The denominators answer different questions._

The **local** miss rate at L2 is 20%. The **global** fraction of initial requests that miss both levels is 2%. With serial lookups, let $T_1,T_2$ be the time spent looking in each level, $m_1,m_2$ their local miss rates and $P_{\rm mem}$ the additional memory time. We pay for L2 only after an L1 miss:

$$
\mathrm{AMAT}=T_1+m_1(T_2+m_2P_{\rm mem}).
$$

For times of 1, 5 and 100 cycles respectively, that's $1+0.1(5+0.2\times100)=3.5$ cycles. Check it by adding the costs over the whole drawing: 1,000 first lookups, 100 second lookups and 20 trips to memory.

$$
\frac{1{,}000(1)+100(5)+20(100)}{1{,}000}=3.5.
$$

These two calculations agree because $0.1\times0.2=0.02$: only a tenth of the initial requests get to L2 in the first place. In a real loop independent reads may overlap, just as in the pipeline example, so this average isn't a stopwatch prediction.

<details markdown="1">
<summary>Why can't we just multiply AMAT by the number of loads?</summary>

That works for our deliberately serialized service model. It doesn't predict the elapsed time of a general program. A processor may have several misses outstanding (**memory-level parallelism**), predict future addresses and fetch their lines early (**prefetching**), or run arithmetic while data is in flight. Conversely, too many outstanding requests can queue for the same link. Writes and dirty replacements also compete for bandwidth.

A useful lower bound for moving a fixed number of bytes across a link is bytes divided by its maximum sustainable bytes per second. That's a different limit from waiting for each dependent load to finish. A column walk might waste bandwidth even if the processor hides some latency. [MIT's latency model](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/pages/c14/c14s1/) and [Intel's optimization manual](https://cdrdv2-public.intel.com/821612/248966-Optimization-Reference-Manual-V1-050.pdf) describe different levels of this problem.

</details>

### 14. Same sum, same array, different access orders

We can now revisit the question about the sum. The order of the reads can change how many times we wait. Whether it actually does depends on how long the data survives. Start with the same square grid as on the cover. This time the numbers inside the diagram are **byte addresses**, and each element takes four bytes, as in the benchmark, rather than a single grayscale byte.

Here are two ways to sum an $N\times N$ array. Use a flat array with **row-major** storage: the second row begins immediately after the first. Treat each element as an unsigned four-byte integer, and use an accumulator wide enough for the exact sum.

```cpp
std::uint64_t row_sum = 0, col_sum = 0;
for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
        row_sum += a[i*n + j];

for (std::size_t j = 0; j < n; ++j)
    for (std::size_t i = 0; i < n; ++i)
        col_sum += a[i*n + j];
```

Here `n` in the code is the side length $N$. Each entry is visited exactly once, so both sums take $N^2$ additions. The notation $\Theta(N^2)$ means this count grows in proportion to the square of the side length. Doubling the side quadruples the additions. It doesn't say that each addition waits equally long for its input.

Why does an array element have the index `i*n + j`? Let $a_0$ be the starting address and $e$ the number of bytes per element. Rows and columns start at 0. To get to row $i$ we skip $iN$ elements. To reach column $j$ we skip another $j$. Convert that count to bytes before adding it to the starting address:

$$
a(i,j)=a_0+e(iN+j).
$$

Increment $j$ and the address advances $e$ bytes. Increment $i$ and it advances $Ne$ bytes. The second loop takes a big step on *every iteration of its inner loop*.

![One four-by-four matrix flattened into consecutive groups of four elements. Row and column walks visit the same bytes in different orders.](/assets/img/posts/cache-memory/14.svg)
_With four bytes per value and 16 bytes per line, a whole row fits in one aligned block. The first column touches every block._

Write the first two columns as block numbers instead of addresses: `0, 1, 2, 3 | 0, 1, 2, 3`. The vertical bar marks the change of column. By contrast, the first two rows give `0, 0, 0, 0 | 1, 1, 1, 1`. How long does block 0 have to wait before its next use?

Before declaring a winner, give the cache room for all four blocks and let them coexist. Both walks need four fills! The column walk takes longer to revisit a block, but it still finds the block when it comes back. Reduce the space to two lines with fully associative LRU and the column walk misses 16 times. The row walk still misses just four times.

<div class="cm-lab tex2jax_ignore" data-local-editor-skip data-cm="7" lang="en"></div>

Start with the scan. For $N=16$, four-byte values, a 256-byte 2-way LRU cache and 16-byte lines, a row walk needs 64 fills. A column walk needs 256. There are 16 slots, enough to hold one block from each row. So why isn't that enough?

<details markdown="1">
<summary>Count the sets visited by a column</summary>

There are eight sets. One row spans four lines. The first column visits sets `0, 4, 0, 4, …`. Each of those two sets must serve eight different blocks through two ways. By the time the next column starts, its first block is gone. Set Ways to Full. With fully associative LRU all 16 active blocks can coexist, cutting the count to 64 misses.

Return **Ways** to its original setting, then change only **Storage** to **Column-major**. Adjacent rows in one column are now neighbors in memory, and the column walk has fewer misses. If you leave Ways at Full, the two walks tie here. Layout and traversal are independent choices.

</details>

### 15. Matrix multiplication: can we use a value before it leaves?

In the sum, we used the neighbors of a value but never needed the value itself again. Matrix multiplication gives us a second opportunity: each input value appears in several calculations. To see why, work out just one entry of the result before thinking about the cache.

Take the first row of A, `[2, 3]`, and the second column of B, `[5, 7]`. Multiply the first numbers together, do the same for the second numbers and add the two products. This operation is a **dot product**. Its result goes at the intersection of that row and column in C.

![A row of A and a column of B stay fixed as k selects two successive pairs of factors. Blank cells are not used in this dot product.](/assets/img/posts/cache-memory/15a.svg)
_Counting from 0, the row is $i=0$, the column $j=1$. At $k=0$ we get $2\times5=10$; at $k=1$ we get $3\times7=21$. Their sum is 31._

To get the neighboring entry in C, keep the same row of A and take a different column of B. So the very same pair of numbers in A gets read again. For matrices with $N$ entries per row we have $N$ products per output entry. The symbol $\sum$ means to add those products, moving $k$ through the corresponding positions:

$$
C_{ij}=\sum_{k=0}^{N-1}A_{ik}B_{kj}.
$$

Fix $i$ and $j$. One element of C is the dot product of a row of A with a column of B. In row-major storage that gives one friendly walk and one unfriendly one. Here and below, the snippets use matrix notation with separate arrays and a result initialized to 0. Assume square matrices of the same size and values small enough that no intermediate result overflows. Read a loop name from the outermost loop to the innermost. In `ijk`, `k` changes fastest. The statement `+=` adds the current product to what is already in C.

```cpp
// ijk: complete one output entry at a time.
for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < n; ++k)
            C[i][j] += A[i][k] * B[k][j];
```

Two independent changes are worth testing. First, transpose B into a second array so `BT[j][k]` contains `B[k][j]`. Both input walks then proceed along rows. We pay for the transpose, which may be worthwhile if we reuse the transposed copy. Second, leave B where it is and exchange the two inner loops:

```cpp
// ikj: update one output row with successive scaled rows of B.
for (int i = 0; i < n; ++i)
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            C[i][j] += A[i][k] * B[k][j];
```

A single `A[i][k]` can now stay in a register while we step along rows of both B and C. For each output entry, the contributions still arrive in increasing order of `k`. The trade-off is that we now keep returning to an entire output row rather than finishing one entry at a time.

Why is this legal? Trace the value 31 in the diagram. The `ijk` loop adds 10 and then 21 before moving on. The `ikj` loop adds 10, updates a different entry of the row, and comes back to add 21. It is still the same two products going into the same destination. The trick is to separate the order in which we **visit** outputs from the order of additions **within** one output.

What if even a row is too big? Split the rows and columns into **tiles**. Take a small square of A, multiply it by the corresponding square of B and add to a square of C. Move both input squares along their common dimension to accumulate the remaining contributions. This is **blocking**. [Cornell's examples of loop interchange and blocking](https://www.cs.cornell.edu/courses/cs3410/2024fa/assignments/cacheblock/instructions.html)

![A six-by-six multiplication highlights two-by-two tiles. The row of the A tile and column of the B tile locate the output tile.](/assets/img/posts/cache-memory/15.svg)
_Each cell holds one number. The heavy lines mark two-by-two tiles. The bracketed indices identify the tile row and column, not a single element. All three panels contribute to the same output tile._

Read the blue tile labels down the page. Their row stays at 1. The orange column stays at 2. The shared position runs through 0, 1 and 2. Each step uses a different pair of tiles, but updates the same four output numbers. This is the same dot product pattern, now with small matrix products in place of scalar products.

<details markdown="1">
<summary>All six loops, including an incomplete last tile</summary>

```cpp
// T > 0. Outer loops choose tiles; inner loops update their entries.
for (int ii = 0; ii < n; ii += T)
    for (int kk = 0; kk < n; kk += T)
        for (int jj = 0; jj < n; jj += T)
            for (int i = ii; i < std::min(ii + T, n); ++i)
                for (int k = kk; k < std::min(kk + T, n); ++k)
                    for (int j = jj; j < std::min(jj + T, n); ++j)
                        C[i][j] += A[i][k] * B[k][j];
```

The diagram follows one tile of C, not the full execution order. In the code the outer loops choose a tile row, then a shared tile index, then an output tile column. The code updates **other tiles in that row of C** before returning to the one shown. Each triple of element indices belongs to just one triple of tiles, so no product is omitted or counted twice. The minimum in each inner loop keeps a partial tile inside the matrix. Don't reset the C tile to 0 inside the `kk` loop: that would discard earlier partial products.

</details>

Return to Lab 07. Choose **Reset**, then **Multiply**. The scan and the product share settings, so check Row-major, $N=16$, 4 B elements, 256 B capacity, 16 B lines and 2 ways. For Blocked keep the tile side at 4.

For each term in a dot product the simulator reads A, then B (or BT), then C, and finally writes C. That's $16^3$ products times four requests, or 16,384 requests in every run.

This is a **chosen order for the model**. The C++ expression doesn't require the CPU to load the operands in that order, and a compiler can keep some values in registers. In the heatmaps the color of each element shows the fraction of its reads that miss. The store to C always hits in this trace because it immediately follows a read of the same element.

A, B (or its transpose) and C occupy consecutive regions starting at byte 0. We use write-back with allocation. The counts exclude preparing the transpose, initializing C and sending out dirty lines left at the end.

| Order | Misses in 16,384 requests |
|:--|--:|
| ijk | 5,400 |
| ikj | 2,568 |
| ijk with BT | 2,568 |
| Blocked, tile side 4 | 2,724 |

Three four-by-four tiles occupy only 192 bytes. Our cache holds 256. Why didn't the tiled loop win? Take the top-left tile of A. Its four line starts are at addresses 0, 64, 128 and 192, mapping to sets 0, 4, 0 and 4. A alone can occupy both ways of those sets. B starts 1,024 bytes after A, and C another 1,024 bytes later. Their corresponding tiles want precisely the same sets. Fitting in the cache **in total** isn't enough. [Lam, Rothberg and Wolf on blocked algorithms](https://suif.stanford.edu/papers/lam-asplos91.pdf)

Try an experiment with only one change. Switch Ways to **Full**. The same 256 bytes now have no set restriction. With `ikj` we get 1,152 misses; the blocked order needs only 576. **The winner changed.** Keeping the tiles together long enough to reuse them mattered more than their total size suggested.

<details markdown="1">
<summary>How much data could a tile save in the ideal case?</summary>

For side length $T$ and element size $e$, the useful bytes in three square tiles give a first estimate:

$$
3T^2e\le C_{\rm usable},\qquad
T\le\sqrt{\frac{C_{\rm usable}}{3e}}.
$$

Now suppose $N$ is a multiple of $T$, and the three tiles stay resident throughout a tile update. The update performs $T^3$ multiply-adds. Reading both inputs and the previous output and writing the new output moves at most $4T^2$ useful elements for that update. Across $(N/T)^3$ updates this gives a budget of $4N^3/T$ useful element transfers if nothing is reused between updates. That's a factor of $T$ improvement over moving four elements per product. The arithmetic count remains $N^3$ multiply-adds.

This is a reuse argument, not a bound on actual bus traffic. Transfers happen in lines; the edges of a tile may share lines with other tiles. Conflicts can force reloading within an update. Registers and vector instructions can change the request stream too. The estimate suggests candidate sizes to test, not a universal optimum.

</details>

### 16. Does the difference survive the compiler?

Changing the loop order in matrix multiplication affected both reads and writes. To isolate the effect of read order on a real computer, return to the simpler experiment from the opening: **add the same array by rows and by columns**. There is no transpose, no multiply and no output matrix to pay for. The fivefold gap reported there was a timing measurement, not a ratio of simulated misses.

I timed the two sums from Section 14 with the same values and a choice of row stride. The inputs were row-major arrays of four-byte unsigned integers, with a 64-bit unsigned total. Each pair of traversals had to produce the same checksum. In the last run of the table, the extra 16 **elements** are 64 **bytes** of padding. They are never included in the sum.

For the same logical width of 2,048 values, the distance between the starts of consecutive rows is either $2{,}048\times4=8{,}192$ bytes or $2{,}064\times4=8{,}256$ bytes. In both cases the inner loop processes exactly 2,048 numbers. In the code only the multiplier used to locate the next row changes: `a[i*stride + j]`. The timings in each column are medians.

| Side | Stride (elements) | Row (ms) | Column (ms) |
|---:|---:|---:|---:|
| 256 | 256 | 0.0375 | 0.0783 |
| 1,024 | 1,024 | 0.4943 | 1.5591 |
| 2,048 | 2,048 | 1.1098 | 5.5629 |
| 2,048 | 2,064 | 1.0827 | 1.9890 |

![Rows and columns timed with and without 16 extra elements at the end of each row. Each range spans the fastest and slowest timed pass.](/assets/img/posts/cache-memory/16.svg)
_The two 2,048-square inputs have identical useful data. Marks show medians of ten passes on an Apple M4 Pro. The ranges show run-to-run variation, not confidence intervals._

With tightly packed rows, the column walk took about **5.01 times** as long as the row walk. After padding, that ratio was **1.84**. The padded column walk itself was about **2.80 times** as fast as the unpadded one. The row walk changed comparatively little.

It is tempting to claim that we have just measured exactly the conflict at the start of this story. We haven't. Even the access patterns are different: our first trace alternated two image rows; the timed code walks whole columns. Changing the stride also changes how the program walks through memory pages and what a prefetcher sees. These are elapsed times, not measured miss counts.

<details markdown="1">
<summary>Reproduce the measurement, then change one variable</summary>

Download the [C++ source](/assets/notebooks/cache-memory.cpp). From its directory, using Clang:

```sh
c++ -O3 -std=c++17 -fno-vectorize -fno-slp-vectorize cache-memory.cpp -o scan
./scan
```

The run here used macOS 27.2.1 and Apple clang 21.0.0, one thread with no core affinity. A 128-byte aligned array of `uint32_t` elements was initialized before timing. Both loops accumulated a `uint64_t` checksum. We checked that the sums agreed, discarded two warm-up pairs per configuration and alternated the order within ten measured pairs. No cache flush between passes. The [CSV](/assets/notebooks/cache-memory-timings.csv) contains all 80 timed passes.

We disabled automatic vectorization to study scalar loops. The inner loops advanced by four bytes and by four times the row stride in elements, respectively. Compile again without the two flags. Does that help both loops equally? If your results differ, check the generated instructions before reasoning from the source.

Hardware counters, where available, can test hypotheses about particular kinds of misses. A tool such as [Cachegrind](https://valgrind.org/docs/manual/cg-manual.html) with cache simulation enabled instead counts events in a model of the compiled program. Neither that model nor the short input trace in Lab 01 is a measurement of what happened inside this CPU.

</details>

## VI. Back to the camera

### 17. What can you change if the layout is fixed?

The measurement suggests trying a different layout, but what if the camera sends tightly packed rows and we must use them as they are? We can borrow an idea from the matrix product: change **when** we read a value without changing **which** values go together.

Return to the original model: two rows, 128 pixels per row, 1 byte per pixel and a direct-mapped cache with eight lines of 16 bytes. We still have to compute the same absolute difference in every column. Can we get down to 16 misses without extra padding or a bigger cache?

<details markdown="1">
<summary>One solution that leaves both the image and the cache alone</summary>

Read the first 16 bytes of A **before** reading any bytes of B. Keep them in registers for this thought experiment. Use them as the corresponding bytes of B arrive. Repeat with the next pair of blocks.

```text
Alternating:  0, 128, 1, 129, 2, 130, ...
Grouped:      0, 1, ..., 15, 128, 129, ..., 143, 16, ...
```

B still evicts A, but only **after the last load from that block of A into registers**. The arithmetic still uses those values, pairing the same pixels as before. We count just the input reads, as in the alternating version. If the temporary values spill to memory, include the extra requests when comparing implementations.

</details>

<div class="cm-lab tex2jax_ignore" data-local-editor-skip data-cm="8" lang="en"></div>

Keep the group size at 16. Look at read 2. Alternating takes B immediately and loses A. Grouped is still reading A. Now compare reads 16 and 17. The second method finally loses A from the cache too. After read 16, the row marked R holds 16 values from A. Read 17 consumes the first pair, leaving 15 waiting. A register is separate from the cache: losing a cached copy doesn't undo a load that's already finished.

Set the group size to 8. We now leave A halfway through a block. When we come back for its other half, we must fetch that block again. At sizes 1, 2, 4, 8 and 16 the misses are respectively 256, 128, 64, 32 and 16. The bars show **bytes**, so multiply each count by 16.

<details markdown="1">
<summary>Why does doubling the group size halve the misses in this example?</summary>

Call the group size $g$. At the start of a new pair of blocks, the first A read misses because that block has never been requested. Within a pair, each switch of rows replaces the other block in the same slot. So every group begins with one miss. The next $g-1$ requests hit: both rows start on line boundaries and each allowed group size divides the line length. Each row needs $128/g$ groups, giving $2(128/g)=256/g$ misses. If a group straddles a line boundary it may require a second fill, and this formula no longer applies.

</details>

Here are four different ways to reach the same count for the original filter. Each starts from the **original** setup and changes just one thing.

| Change | Misses | Trade-off |
|:---|---:|:---|
| None | 256 | Alternating reads |
| Add 16 B per row | 16 | Control the layout |
| Use two ways | 16 | More lookup logic |
| Double capacity | 16 | More storage |
| Read in groups of 16 | 16 | Keep values until used |

Each row changes just one thing. They all start cold. Doubling capacity works here because blocks 0 and 8 now have **different indices**. It would not help if B were 256 bytes away. And if padding required copying a whole image just to read it once, the copy itself might cost more than the original loop.

The important question about the next request is no longer just “is the data nearby?” It's **what else must stay here until I use it again?** That's something we can often answer with a pencil, long before we run a benchmark.

### Practice: predict the next miss

Assume an empty cache with 16-byte lines. Use the camera's original direct mapping unless the question says otherwise.

<details markdown="1">
<summary>1. Starting at address 37, how many blocks will a 16-byte read touch?</summary>

Two: bytes 37 through 47 in one, 48 through 52 in the other. A 16-byte read starting at 32 would need only one. Alignment matters even when the payload is exactly one line.

</details>

<details markdown="1">
<summary>2. After reading 37, 165 and 38, what tag is in set 2?</summary>

Tag 0. Block 2 arrives, block 10 replaces it, then block 2 returns. All three requests miss.

</details>

<details markdown="1">
<summary>3. Which parts of the address change on a move from 37 to 53?</summary>

The index changes from 2 to 3. The offset stays 5 and the tag stays 0. A one-line step does not always preserve the tag: try 117 to 133.

</details>

<details markdown="1">
<summary>4. With 128 bytes of padding, would doubling capacity solve the conflict?</summary>

No. A stride of 256 bytes is 16 lines. With 16 slots and one way that's a full trip around the indices. Two ways at the original capacity would be enough for this pair of rows.

</details>

<details markdown="1">
<summary>5. In a two-way set, does a hit ever affect the next miss?</summary>

Try blocks `A B A C A`, all mapping to the same set. On the third access LRU refreshes A's position, so C evicts B and the last A hits. FIFO evicts A instead.

</details>

<details markdown="1">
<summary>6. Does a write-back cache always send fewer bytes?</summary>

No. Change one byte of a resident line and immediately evict it. In Lab 06, write-through sends one byte while write-back sends 16. Actual transfer sizes depend on the interface.

</details>

<details markdown="1">
<summary>7. Half the L2 misses disappear. Does average latency halve?</summary>

Keep the other quantities in Section 13 fixed. Ten of 1,000 loads now reach memory instead of 20. The cost is $1+0.1(5+0.1\times100)=2.5$ cycles instead of $3.5$. The other costs remain.

</details>

### Three coding problems

Open Chapter 10 of the [notebook](/assets/notebooks/cache-memory.ipynb). Run the earlier cells first. Replace each stub, then uncomment its grading call. Reference answers follow the problems.

1. **Implement LRU.** Write `my_cache`. Consume the addresses once, even if they come from a generator. Return `(hits, misses)`. The grader checks your decisions by counting distinct competitors since the previous use.
2. **Spend as little padding as possible.** Write `my_padding`. Among all gaps up to the budget, return the smallest gap attaining the minimum miss count. Test individual bytes too: the optimum need not be a multiple of the line size.
3. **Keep the same product.** Write `my_schedule` to yield each `(i, j, k)` once. Beat 95,424 bytes of traffic at $N=16$ without moving the matrices. The grader also checks $N=3$ and $N=5$ so partial tiles matter.

If a different loop wins on your computer, keep both results. Which assumption of the trace model would you test first?

[Python notebook](/assets/notebooks/cache-memory.ipynb) / [C++ benchmark](/assets/notebooks/cache-memory.cpp) / [Raw timings](/assets/notebooks/cache-memory-timings.csv)
