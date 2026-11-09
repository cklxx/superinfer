# Coding hidden-input contract audit

Audit date: 2026-11-09. Scope: the first 80 numerically sorted MBPP+ task IDs
at release revision `dadf43da556a00f7bacd71cb154f2932757d9144`.
This is a manual semantic review of every task plus automated validation of every
serialized input against the upstream preconditions, not a completeness proof.

- OriginFmt SHA256: `7a5aec547b134fa297ee6c45f829298aa3f58de02547b8d8a5c3d85d9cb10efc`.
- Contract source `MbppPlus.jsonl.gz` SHA256:
  `af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63`.
- Reviewed **8,711 serialized input/result pairs across 80 tasks**.
- **0 tasks** have a serialized input violating the explicit upstream assertions.
- **11 tasks dropped** for additional unspecified semantics or incorrect oracles;
  **69 retained**, without replacing candidates or editing expected values.
- Retained prompts explicitly include the upstream preconditions. This is a
  change from stock MBPP prompts, not a claim that stock prompts were adequate.

Input contracts alone do not specify outputs. For example, MBPP 119's contract
allows arbitrary multiplicities in a sorted integer list, but its XOR oracle is
only correct under stronger, unstated restrictions. Passing an upstream contract
therefore does not suffice to retain a task.

## Per-task decisions

Keep decisions concern the pinned input/result pairs and visible examples with
the declared preconditions, not every possible input. Ordinary Python numeric,
sorting, container, and string conventions are used where the examples agree.
A test has 30 seconds for its entire input loop, not 30 seconds per input.

| ID | Decision | Contract and semantic finding |
| ---: | --- | --- |
| 2 | Keep | Tuple preconditions; comparator checks shared elements as a set. |
| 3 | Keep | Positive integers; non-primality includes 1. |
| 4 | Keep | Integer list and valid top-n bound; descending values retain duplicates. |
| 6 | Keep | Signed integers; Python bitwise one-bit difference. |
| 7 | Keep | Word-boundary interpretation fits pinned punctuation; order ignored. |
| 8 | Keep | Numeric-list elementwise squares. |
| 9 | Keep | Nonempty string; least positive restoring rotation. |
| 11 | Keep | One-character target; remove first/last original occurrences. |
| 12 | Keep | Rectangular numeric matrix; ascending row sums; tied rows identical. |
| 14 | Keep | Positive prism dimensions and ordinary volume formula. |
| 16 | Drop | Underscore-free strings accepted despite joined-with-underscore wording. |
| 17 | Keep | Positive side length and square perimeter. |
| 18 | Keep | Nonempty strings; remove characters belonging to the second string. |
| 19 | Keep | Integer-list duplicate detection. |
| 20 | Keep | Function name identifies Woodall-number membership despite prompt typo. |
| 56 | Keep | Nonnegative integer decimal reversal and arithmetic relation. |
| 57 | Keep | Every pinned digit list is nonempty; descending digit concatenation. |
| 58 | Keep | Signed integer pairs; no pinned pair contains zero. |
| 59 | Keep | Positive-index octagonal-number formula. |
| 61 | Keep | Digit string; all pinned digits are ASCII. |
| 62 | Keep | Numeric-list minimum; pinned lists are nonempty. |
| 63 | Keep | Examples establish absolute within-pair differences. |
| 64 | Drop | Equal second values require an unstated stable tie order. |
| 65 | Keep | Recursive numerical-list precondition and flattening sum. |
| 66 | Keep | Count strictly positive numerical elements. |
| 67 | Keep | Bounded nonnegative index; Bell numbers including B0=1. |
| 68 | Keep | Numerical non-strict monotonicity; empty/singleton lists allowed. |
| 69 | Keep | Examples establish contiguous-sublist matching. |
| 70 | Keep | Tuple lengths; no pinned empty outer list. |
| 71 | Keep | Ascending numerical list sort. |
| 72 | Keep | Positive integer difference-of-squares criterion. |
| 74 | Drop | One-way mapping oracle differs from bijective pattern matching. |
| 75 | Keep | Integer tuples and positive divisor; preserve matching tuple order. |
| 77 | Keep | Integer divisibility by 11. |
| 79 | Keep | Alphabetic string length parity. |
| 80 | Keep | Nonnegative tetrahedral index; pinned sizes avoid numeric precision loss. |
| 82 | Keep | Positive sphere radius; volume within upstream numeric tolerance. |
| 84 | Keep | Positive Newman-Conway index and standard recurrence. |
| 85 | Keep | Positive sphere radius; surface area within tolerance. |
| 86 | Keep | Positive centered-hexagonal index. |
| 87 | Keep | Visible conflicting keys establish dictionary precedence. |
| 88 | Keep | Element-frequency dictionary; pinned elements hashable. |
| 89 | Keep | Integer predecessor. |
| 90 | Keep | Nonempty string list and maximum word length. |
| 91 | Keep | Substring membership in list elements; empty cases conventional. |
| 92 | Drop | Two-digit undulating-number convention is unstated. |
| 93 | Keep | Integer exponentiation, including negative powers and conventional 0**0. |
| 94 | Drop | Tied minima require an unstated first-occurrence choice. |
| 95 | Keep | Nonempty outer list; minimum inner length can be zero. |
| 96 | Keep | Positive integer divisor count. |
| 97 | Keep | Hashable elements in one-level nested lists; frequency dictionary. |
| 98 | Keep | Nonempty numeric sequence; product divided by length. |
| 99 | Keep | Signed binary string, without prefix or redundant zeros. |
| 100 | Keep | Nonnegative integer; examples establish strictly next palindrome. |
| 101 | Keep | Declared 1-based index bounds. |
| 102 | Drop | Malformed snake case requires unexplained underscore preservation/creation. |
| 103 | Drop | Eulerian-number oracle has incorrect empty-permutation base case. |
| 104 | Keep | String sublists sorted lexicographically. |
| 105 | Keep | Actual Boolean elements; count True. |
| 106 | Keep | Tuple/list preconditions; append list elements to tuple. |
| 108 | Keep | Concatenate and sort three numeric lists, retaining duplicates. |
| 109 | Drop | Partial binary rotations require an unstated direction. |
| 111 | Keep | Nested-list intersection; comparison ignores order; outer lists nonempty. |
| 113 | Drop | Empty/whitespace strings yield None instead of Boolean False. |
| 116 | Keep | Nonempty positive-integer tuple; concatenate decimal representations. |
| 118 | Keep | Literal space splitting, including empty fields. |
| 119 | Drop | XOR result is wrong for contract-valid odd multiplicities. |
| 120 | Keep | Numeric pairs; maximal absolute product; pinned lists nonempty. |
| 123 | Keep | Positive inclusive bound; independent divisor-sum interpretation agrees. |
| 124 | Keep | Real/imaginary components; phase in radians; zero uses conventional 0.0. |
| 125 | Keep | Binary string; examples establish zeros-minus-ones, not absolute difference. |
| 126 | Keep | Positive integers; sum divisors of gcd. |
| 127 | Keep | Exact integer multiplication. |
| 128 | Keep | Examples and contract establish a string of words, despite list wording. |
| 129 | Drop | Repeated-entry matrices accepted without defining generalized magic squares. |
| 130 | Keep | Maximum frequency; visible tie establishes first-occurrence choice. |
| 131 | Keep | Reverse ASCII vowels; preserve case/positions and exclude y. |
| 132 | Keep | String-tuple concatenation established by examples. |
| 133 | Keep | Sum strictly negative numerical elements. |
| 135 | Keep | Nonnegative hexagonal-number index. |

## Concrete rejection evidence

| ID | Actual hidden case | Oracle | Defensible alternative |
| ---: | --- | --- | --- |
| 16 | `text_lowercase_underscore('abc')` | `True` | `False`: no sequences joined by underscores. |
| 64 | Sort `('Social sciences',82), ('Computer Science',82)` by second value | Preserves this order | The reverse tied order is equally sorted; no stability promised. |
| 74 | Six red colors, patterns `a,b,c,a,b,c` | `True` | `False` for bijective pattern matching. |
| 92 | `is_undulating(82)` | `True` | `False` under the usual at-least-three-digit definition. |
| 94 | `index_minimum([('Charlie',100),('Bob',100)])` | `'Charlie'` | `'Bob'` has the same minimum second value. |
| 102 | `snake_to_camel('_')` | `'__'` | Separator removal gives `''`; duplicating underscores is unstated. |
| 103 | `eulerian_num(0,0)` | `0` | `1`: the empty permutation has zero descents. |
| 109 | `odd_Equivalent('10000100110011',5)` | `1` | Right rotations give `3`; visible full cycles cannot establish direction. |
| 113 | `check_integer('')` | `None` | `False`: it does not represent an integer. |
| 119 | `search([4,5,5,5])` | `1` | `4` is the unique singleton; sorted input satisfies the contract. |
| 129 | `magic_square_test([[7,7],[7,7]])` | `True` | `False` under the ordinary distinct-entry definition. |

The reviewer's six natural-solution probes (74, 92, 102, 109, 113, 119) are all
excluded. The builder still checks all 80 candidates' original input contracts
before semantic exclusion. Every retained task additionally passes the canonical
solution and rejects always-None, missing-function, and syntax-error answers.
Expected values and numerical comparison rules are never rewritten.
