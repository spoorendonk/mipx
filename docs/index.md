# mipx

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- docs:start -->
:end-before: <!-- figure:start -->
```

% Drawn by figures/make_figure.py from mipx solves; one copy per colour mode.

```{figure} figures/integer-program-light.svg
:figclass: only-light
:align: center
:width: 460px
:alt: A polygon of feasible points with the integer points marked in it; a dashed line cuts off the corner with the LP optimum and passes through the integer optimum.

An integer program in two variables: the cut removes the optimum of the LP
relaxation and no integer point.
```

```{figure} figures/integer-program-dark.svg
:figclass: only-dark
:align: center
:width: 460px
:alt: A polygon of feasible points with the integer points marked in it; a dashed line cuts off the corner with the LP optimum and passes through the integer optimum.

An integer program in two variables: the cut removes the optimum of the LP
relaxation and no integer point.
```

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- figure:end -->
```

```{toctree}
:hidden:

quickref
options
results
method
C++ reference <cpp>
Python reference <autoapi/mipx/index>
```
