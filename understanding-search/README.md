---
title: Understanding search algorithms with the 8-puzzle
emoji: 🧩
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Interactive benchmark of search algorithms on the 8-puzzle
---

# Understanding search algorithms with the 8-puzzle

An interactive explainer and benchmark of heuristic search on the 8-puzzle. You can step through A*, take its heuristics apart tile by tile, and compare eight solvers against each other. Everything runs in the browser.

**Live website:** https://huggingface.co/spaces/jpacilo/understanding-search

The page has four parts:

1. **The puzzle.** Slide tiles, deal a board at an exact optimal distance (1 to 30 moves), and play back a shortest solution.
2. **How A\* searches.** Step through A* with its OPEN and CLOSED lists and watch the search tree grow. The pseudocode and theory sit beside it: admissibility, consistency, the set of boards A* must expand, and why memory is the real limit.
3. **What makes a good heuristic.** Per-tile breakdowns of four heuristics on the current board, and each one's mean value against the true distance over all 181k reachable boards.
4. **Benchmark.** Eight solvers on the current board, and on a seeded suite of boards at every even distance from 2 to 30. It reports states expanded, effective branching factor b\*, peak memory, time and solution length.

A glossary explains every term in plain words, and the references list the papers behind each idea.

## Solvers and heuristics

| Name | Short for | Optimal? | Idea |
|---|---|---|---|
| BFS | Breadth-first search | Yes | Explore level by level, nearest boards first |
| DFS | Depth-first search | No | Follow one branch as deep as it goes |
| Greedy | Greedy best-first search (h₂) | No | Always expand the board that looks closest to the goal |
| A\* | A-star search | With an admissible h | Expand the board with the smallest g + h |
| IDA\* | Iterative-deepening A\* (LC) | Yes | Depth-first passes under a rising f bound, using O(d) memory |

A\* runs with each of four heuristics:

| Heuristic | What it counts | Admissible? |
|---|---|---|
| h₁ | Tiles not on their goal cell | Yes |
| h₂ | Sum of each tile's Manhattan (row + column) distance to its goal cell | Yes |
| LC | Manhattan distance + 2 for each tile that must leave a reversed row or column (linear conflict) | Yes |
| h₃ | Nilsson's sequence score, P + 3S | No |

