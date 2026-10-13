# Batch state layout (M1.1)

> Half a page. One sentence of justification per choice, citing a measurement
> (guide chapter 6, exercise 6.5). Fill in each section and delete the prompts.

## Layout

_SoA `Y[species][state]` or AoS `Y[state][species]`? Measured ratio from `ch06_layout` (NS = 53 and NS = 10):_

## Leading dimension

_How is `ld` computed from `n`, and why that multiple?_

## Thread mapping assumed

_Thread-per-state or warp-per-state, and why the layout fits it._

## Buffer contents and offsets

_Which arrays (T, P, Y, wdot, Q) live in the allocation, and at which offsets._

## Padding states

_What values fill states `n..ld-1`, and why zeros are not safe._

## Host interface

_AoS on the host, SoA on the device? Where does packing happen?_
