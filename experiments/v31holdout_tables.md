# v31holdout summary

## Semi-sim ER differences per cell (median over infants, 95% infant bootstrap)

### H1 (n=7)

| comparison | band | wins | losses | ties | median Δ range |
|---|---|---|---|---|---|
| v3 − aas | low | 11 | 0 | 13 | -1.84 … +7.95 |
| v3 − aas | high | 24 | 0 | 0 | +4.37 … +9.09 |
| v3 − st | low | 4 | 0 | 20 | +0.11 … +4.16 |
| v3 − st | high | 24 | 0 | 0 | +1.28 … +3.40 |
| v3 − arls | low | 13 | 0 | 11 | -0.27 … +8.86 |
| v3 − arls | high | 24 | 0 | 0 | +2.52 … +6.84 |

### H2a (n=69)

| comparison | band | wins | losses | ties | median Δ range |
|---|---|---|---|---|---|
| v3 − aas | low | 16 | 0 | 8 | -0.04 … +6.20 |
| v3 − aas | high | 24 | 0 | 0 | +3.20 … +7.16 |
| v3 − st | low | 24 | 0 | 0 | +0.45 … +3.65 |
| v3 − st | high | 24 | 0 | 0 | +0.88 … +2.57 |
| v3 − arls | low | 24 | 0 | 0 | +1.21 … +7.75 |
| v3 − arls | high | 24 | 0 | 0 | +3.04 … +7.29 |

### H2a-test (n=34)

| comparison | band | wins | losses | ties | median Δ range |
|---|---|---|---|---|---|
| v3 − aas | low | 16 | 1 | 7 | -0.20 … +6.54 |
| v3 − aas | high | 24 | 0 | 0 | +3.18 … +6.89 |
| v3 − st | low | 23 | 0 | 1 | +0.43 … +3.74 |
| v3 − st | high | 24 | 0 | 0 | +0.93 … +3.02 |
| v3 − arls | low | 24 | 0 | 0 | +1.18 … +7.77 |
| v3 − arls | high | 24 | 0 | 0 | +3.16 … +7.84 |

### H2a-train (n=35)

| comparison | band | wins | losses | ties | median Δ range |
|---|---|---|---|---|---|
| v3 − aas | low | 16 | 0 | 8 | +0.02 … +6.13 |
| v3 − aas | high | 24 | 0 | 0 | +3.09 … +7.16 |
| v3 − st | low | 23 | 0 | 1 | +0.35 … +3.60 |
| v3 − st | high | 24 | 0 | 0 | +0.41 … +1.87 |
| v3 − arls | low | 24 | 0 | 0 | +1.10 … +7.74 |
| v3 − arls | high | 24 | 0 | 0 | +3.03 … +6.79 |

### H2b (n=70)

| comparison | band | wins | losses | ties | median Δ range |
|---|---|---|---|---|---|
| v3 − aas | low | 16 | 1 | 7 | -0.23 … +6.85 |
| v3 − aas | high | 24 | 0 | 0 | +3.75 … +7.79 |
| v3 − st | low | 24 | 0 | 0 | +0.44 … +3.72 |
| v3 − st | high | 24 | 0 | 0 | +0.83 … +2.56 |
| v3 − arls | low | 24 | 0 | 0 | +1.07 … +8.83 |
| v3 − arls | high | 24 | 0 | 0 | +2.94 … +7.78 |

### H2b-test (n=35)

| comparison | band | wins | losses | ties | median Δ range |
|---|---|---|---|---|---|
| v3 − aas | low | 16 | 1 | 7 | -0.33 … +6.76 |
| v3 − aas | high | 24 | 0 | 0 | +3.75 … +7.80 |
| v3 − st | low | 19 | 0 | 5 | +0.29 … +3.72 |
| v3 − st | high | 24 | 0 | 0 | +0.98 … +2.61 |
| v3 − arls | low | 24 | 0 | 0 | +0.93 … +8.91 |
| v3 − arls | high | 24 | 0 | 0 | +2.87 … +7.59 |

### H2b-train (n=35)

| comparison | band | wins | losses | ties | median Δ range |
|---|---|---|---|---|---|
| v3 − aas | low | 17 | 0 | 7 | -0.18 … +6.94 |
| v3 − aas | high | 24 | 0 | 0 | +2.92 … +7.78 |
| v3 − st | low | 23 | 0 | 1 | +0.48 … +3.74 |
| v3 − st | high | 24 | 0 | 0 | +0.54 … +2.49 |
| v3 − arls | low | 24 | 0 | 0 | +1.25 … +8.69 |
| v3 − arls | high | 24 | 0 | 0 | +3.70 … +8.11 |

## Native ECG-locked artifact

| set | band | n | raw detectable | still: v3 | still: AAS | still: ST | still: ARLS | introduced v3/AAS | change% v3 / AAS |
|---|---|---|---|---|---|---|---|---|---|
| H1 | low | 7 | 3 | 0 | 0 | 3 | 0 | 1/1 | 6.3 / 9.0 |
| H1 | high | 7 | 5 | 2 | 3 | 5 | 1 | 0/0 | 9.9 / 17.5 |
| H2a | low | 69 | 31 | 5 | 2 | 24 | 5 | 5/1 | 9.0 / 8.9 |
| H2a | high | 69 | 49 | 15 | 35 | 49 | 3 | 1/10 | 10.4 / 23.4 |
| H2a-test | low | 34 | 13 | 3 | 1 | 10 | 4 | 3/1 | 9.0 / 9.4 |
| H2a-test | high | 34 | 23 | 7 | 18 | 23 | 3 | 0/7 | 10.3 / 26.7 |
| H2a-train | low | 35 | 18 | 2 | 1 | 14 | 1 | 2/0 | 9.0 / 8.3 |
| H2a-train | high | 35 | 26 | 8 | 17 | 26 | 0 | 1/3 | 10.4 / 21.2 |
| H2b | low | 70 | 35 | 10 | 6 | 29 | 5 | 5/0 | 9.3 / 8.6 |
| H2b | high | 70 | 54 | 9 | 29 | 52 | 3 | 0/8 | 11.0 / 22.6 |
| H2b-test | low | 35 | 15 | 4 | 3 | 12 | 3 | 3/0 | 9.5 / 8.9 |
| H2b-test | high | 35 | 26 | 2 | 18 | 24 | 3 | 0/4 | 10.4 / 23.3 |
| H2b-train | low | 35 | 20 | 6 | 3 | 17 | 2 | 2/0 | 8.8 / 8.0 |
| H2b-train | high | 35 | 28 | 7 | 11 | 28 | 0 | 0/4 | 12.1 / 22.4 |
