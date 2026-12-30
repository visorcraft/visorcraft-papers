# MongrelKV paper results

Values in percent or percentage points. Brackets are 95% paired intervals. n/a = not run or excluded.

## Arms found

| checkpoint | arm | origin | correct/n | invalid verdicts | ledger correct |
|---|---|---|---|---|---|
| v8/180 | T | new | 281/500 | 0 | 281 |
| v8/180 | F | new | 283/500 | 0 |  |
| v8/180 | G | new | 238/500 | 0 |  |
| v8/180 | Q | new | 236/500 | 0 | 236 |
| v8/180 | FQ | new | 278/500 | 0 |  |
| v8base/180 | T | new | 259/500 | 0 | 259 |
| v8base/180 | F | new | 262/500 | 0 |  |
| v8base/180 | G | new | 234/500 | 0 |  |
| v8base/180 | Q | new | 231/500 | 0 | 231 |
| v8base/180 | FQ | new | 267/500 | 0 |  |
| v8base_180_v2/10 | T | new | 267/500 | 0 | 267 |
| v8base_180_v2/10 | F | new | 269/500 | 0 |  |
| v8base_180_v2/10 | G | new | 235/500 | 0 |  |
| v8base_180_v2/10 | Q | new | 236/500 | 0 | 236 |
| v8base_180_v2/10 | FQ | new | 271/500 | 0 |  |
| v8base_180_v2/20 | T | new | 268/500 | 0 | 268 |
| v8base_180_v2/20 | F | new | 263/500 | 0 |  |
| v8base_180_v2/20 | G | new | 235/500 | 0 |  |
| v8base_180_v2/20 | Q | new | 236/500 | 0 | 236 |
| v8base_180_v2/20 | FQ | new | 271/500 | 0 |  |
| v8base_180_v2/30 | T | new | 266/500 | 0 | 266 |
| v8base_180_v2/30 | F | new | 267/500 | 0 |  |
| v8base_180_v2/30 | G | new | 232/500 | 0 | 232 |
| v8base_180_v2/30 | Q | new | 239/500 | 0 | 239 |
| v8base_180_v2/30 | FQ | new | 268/500 | 0 |  |
| v8anchor/30 | T | new | 264/500 | 0 | 264 |
| v8anchor/30 | F | new | 265/500 | 0 |  |
| v8anchor/30 | G | new | 235/500 | 0 |  |
| v8anchor/30 | Q | new | 240/500 | 0 | 240 |
| v8anchor/30 | FQ | new | 274/500 | 0 |  |
| frozen base | T | new | 224/500 | 0 | 224 |
| frozen base | F | new | 223/500 | 0 |  |
| frozen base | G | new | 202/500 | 0 |  |
| frozen base | Q | new | 204/500 | 0 | 204 |

## tab:p1  Ladder on LongMemEval-S (accuracy %; F=T text = % identical answers)

| Checkpoint | T | F | G | Q | F=T text (pred) | F=T text (raw_pred) |
|---|---|---|---|---|---|---|
| v8/180 | 56.2 | 56.6 | 47.6 | 47.2 | 80.8 | 80.8 |
| v8base/180 | 51.8 | 52.4 | 46.8 | 46.2 | 79.4 | 79.4 |
| v8base_180_v2/10 | 53.4 | 53.8 | 47.0 | 47.2 | 81.8 | 81.8 |
| v8base_180_v2/20 | 53.6 | 52.6 | 47.0 | 47.2 | 77.4 | 77.4 |
| v8base_180_v2/30 | 53.2 | 53.4 | 46.4 | 47.8 | 79.2 | 79.2 |
| v8anchor/30 | 52.8 | 53.0 | 47.0 | 48.0 | 82.6 | 82.6 |

## tab:p2  Decomposition (points, stratified paired bootstrap, seed 42)

| Checkpoint | F-T | G-F | G-T | Q-G |
|---|---|---|---|---|
| v8/180 | +0.4 [-1.0, +1.8] | -9.0 [-13.0, -5.0] | -8.6 [-12.6, -4.6] | -0.4 [-2.6, +1.8] |
| v8base/180 | +0.6 [-0.6, +1.8] | -5.6 [-10.0, -1.2] | -5.0 [-9.4, -0.6] | -0.6 [-2.8, +1.6] |
| v8base_180_v2/10 | +0.4 [-1.0, +1.8] | -6.8 [-11.0, -2.8] | -6.4 [-10.6, -2.4] | +0.2 [-1.8, +2.2] |
| v8base_180_v2/20 | -1.0 [-2.4, +0.2] | -5.6 [-9.8, -1.6] | -6.6 [-10.8, -2.6] | +0.2 [-2.2, +2.6] |
| v8base_180_v2/30 | +0.2 [-1.0, +1.4] | -7.0 [-11.2, -3.0] | -6.8 [-11.0, -2.8] | +1.4 [-0.6, +3.4] |
| v8anchor/30 | +0.2 [-1.2, +1.6] | -6.0 [-9.8, -2.0] | -5.8 [-9.6, -2.0] | +1.0 [-1.4, +3.4] |
| frozen base | -0.2 [-1.0, +0.6] | -4.2 [-7.4, -1.0] | -4.4 [-7.6, -1.2] | +0.4 [-1.2, +2.0] |

Margin checks. Path: |F-T| <= 2. Quantization equivalence: 90% CI of Q-G inside +/-3.

- v8/180: path PASS; quant EQUIVALENT (90% CI [-2.2, +1.4], McNemar p=0.8601); F gate long cos=0.999828 decode min cos=0.999606
- v8base/180: path PASS; quant EQUIVALENT (90% CI [-2.4, +1.2], McNemar p=0.7201); F gate long cos=0.999739 decode min cos=0.999252
- v8base_180_v2/10: path PASS; quant EQUIVALENT (90% CI [-1.6, +2.0], McNemar p=1.0000); F gate long cos=0.99982 decode min cos=0.998739
- v8base_180_v2/20: path PASS; quant EQUIVALENT (90% CI [-1.8, +2.2], McNemar p=1.0000); F gate long cos=0.999448 decode min cos=0.999627
- v8base_180_v2/30: path PASS; quant NOT SHOWN (90% CI [-0.4, +3.2], McNemar p=0.2478); F gate long cos=0.999323 decode min cos=0.999505
- v8anchor/30: path PASS; quant EQUIVALENT (90% CI [-1.0, +3.0], McNemar p=0.5114); F gate long cos=0.999597 decode min cos=0.999323
- frozen base: path PASS; quant EQUIVALENT (90% CI [-1.0, +1.8], McNemar p=0.8145); F gate long cos=0.999936 decode min cos=0.999929

## Quantized complete state (FQ = 24 layers, INT8 on 23 and INT4 elsewhere; F8 = 24 layers uniform INT8)

| Checkpoint | T | F | FQ | G | Q | FQ-F | FQ-T | FQ-G | Q-FQ | (Q-G)-(FQ-F) |
|---|---|---|---|---|---|---|---|---|---|---|
| v8/180 | 56.2 | 56.6 | 55.6 | 47.6 | 47.2 | -1.0 [-3.2, +1.2] | -0.6 [-2.6, +1.4] | +8.0 [+4.2, +12.0] | -8.4 [-12.2, -4.8] | +0.6 [-2.6, +3.8] |
| v8base/180 | 51.8 | 52.4 | 53.4 | 46.8 | 46.2 | +1.0 [-1.2, +3.2] | +1.6 [-0.6, +3.8] | +6.6 [+2.4, +10.8] | -7.2 [-11.4, -3.0] | -1.6 [-4.8, +1.4] |
| v8base_180_v2/10 | 53.4 | 53.8 | 54.2 | 47.0 | 47.2 | +0.4 [-1.8, +2.6] | +0.8 [-1.4, +3.0] | +7.2 [+3.2, +11.2] | -7.0 [-11.0, -3.0] | -0.2 [-3.0, +2.6] |
| v8base_180_v2/20 | 53.6 | 52.6 | 54.2 | 47.0 | 47.2 | +1.6 [-0.4, +3.6] | +0.6 [-1.4, +2.6] | +7.2 [+3.2, +11.2] | -7.0 [-11.0, -3.0] | -1.4 [-4.4, +1.6] |
| v8base_180_v2/30 | 53.2 | 53.4 | 53.6 | 46.4 | 47.8 | +0.2 [-1.8, +2.2] | +0.4 [-1.8, +2.4] | +7.2 [+3.4, +11.2] | -5.8 [-9.8, -1.8] | +1.2 [-1.8, +4.4] |
| v8anchor/30 | 52.8 | 53.0 | 54.8 | 47.0 | 48.0 | +1.8 [-0.2, +4.0] | +2.0 [+0.0, +4.0] | +7.8 [+3.8, +11.8] | -6.8 [-10.8, -2.8] | -0.8 [-4.0, +2.2] |

| Checkpoint | metric | T | F | FQ | F8 | G | Q |
|---|---|---|---|---|---|---|---|
| v8/180 | accuracy | 56.2 | 56.6 | 55.6 | n/a | 47.6 | 47.2 |
| v8/180 | answerable | 55.11 | 55.32 | 54.26 | n/a | 48.72 | 48.09 |
| v8/180 | correct abstentions | 22 | 23 | 23 | n/a | 9 | 10 |
| v8/180 | false abstention | 8.72 | 8.72 | 7.87 | n/a | 4.47 | 4.68 |
| v8base/180 | accuracy | 51.8 | 52.4 | 53.4 | n/a | 46.8 | 46.2 |
| v8base/180 | answerable | 50.43 | 50.85 | 51.49 | n/a | 48.30 | 47.87 |
| v8base/180 | correct abstentions | 22 | 23 | 25 | n/a | 7 | 6 |
| v8base/180 | false abstention | 11.91 | 12.34 | 11.06 | n/a | 2.77 | 2.13 |
| v8base_180_v2/10 | accuracy | 53.4 | 53.8 | 54.2 | n/a | 47.0 | 47.2 |
| v8base_180_v2/10 | answerable | 51.28 | 51.91 | 52.77 | n/a | 48.51 | 48.51 |
| v8base_180_v2/10 | correct abstentions | 26 | 25 | 23 | n/a | 7 | 8 |
| v8base_180_v2/10 | false abstention | 10.85 | 10.21 | 8.94 | n/a | 2.13 | 2.77 |
| v8base_180_v2/20 | accuracy | 53.6 | 52.6 | 54.2 | n/a | 47.0 | 47.2 |
| v8base_180_v2/20 | answerable | 52.13 | 51.49 | 52.77 | n/a | 48.30 | 48.72 |
| v8base_180_v2/20 | correct abstentions | 23 | 21 | 23 | n/a | 8 | 7 |
| v8base_180_v2/20 | false abstention | 8.51 | 8.30 | 7.45 | n/a | 2.77 | 2.55 |
| v8base_180_v2/30 | accuracy | 53.2 | 53.4 | 53.6 | n/a | 46.4 | 47.8 |
| v8base_180_v2/30 | answerable | 51.91 | 52.34 | 52.34 | n/a | 47.66 | 49.36 |
| v8base_180_v2/30 | correct abstentions | 22 | 21 | 22 | n/a | 8 | 7 |
| v8base_180_v2/30 | false abstention | 8.72 | 9.15 | 7.45 | n/a | 3.19 | 2.98 |
| v8anchor/30 | accuracy | 52.8 | 53.0 | 54.8 | n/a | 47.0 | 48.0 |
| v8anchor/30 | answerable | 51.49 | 51.70 | 53.83 | n/a | 48.30 | 49.15 |
| v8anchor/30 | correct abstentions | 22 | 22 | 21 | n/a | 8 | 9 |
| v8anchor/30 | false abstention | 6.38 | 5.96 | 5.32 | n/a | 0.85 | 0.64 |

- v8/180 FQ-F: -1.0 [-3.2, +1.2], McNemar p=0.4731, 90% CI [-2.8, +0.8], within +/-3: yes
- v8/180 FQ-T: -0.6 [-2.6, +1.4], McNemar p=0.7011, 90% CI [-2.2, +1.0]
- v8/180 FQ-G: +8.0 [+4.2, +12.0], McNemar p=0.0001, 90% CI [+4.8, +11.4]
- v8/180 Q-FQ: -8.4 [-12.2, -4.8], McNemar p=0.0000, 90% CI [-11.6, -5.4]
- v8base/180 FQ-F: +1.0 [-1.2, +3.2], McNemar p=0.4731, 90% CI [-0.8, +2.8], within +/-3: yes
- v8base/180 FQ-T: +1.6 [-0.6, +3.8], McNemar p=0.2153, 90% CI [-0.2, +3.4]
- v8base/180 FQ-G: +6.6 [+2.4, +10.8], McNemar p=0.0037, 90% CI [+3.0, +10.2]
- v8base/180 Q-FQ: -7.2 [-11.4, -3.0], McNemar p=0.0016, 90% CI [-10.8, -3.6]
- v8base_180_v2/10 FQ-F: +0.4 [-1.8, +2.6], McNemar p=0.8601, 90% CI [-1.4, +2.2], within +/-3: yes
- v8base_180_v2/10 FQ-T: +0.8 [-1.4, +3.0], McNemar p=0.6076, 90% CI [-1.2, +2.8]
- v8base_180_v2/10 FQ-G: +7.2 [+3.2, +11.2], McNemar p=0.0007, 90% CI [+3.8, +10.6]
- v8base_180_v2/10 Q-FQ: -7.0 [-11.0, -3.0], McNemar p=0.0009, 90% CI [-10.4, -3.8]
- v8base_180_v2/20 FQ-F: +1.6 [-0.4, +3.6], McNemar p=0.1686, 90% CI [+0.0, +3.2], within +/-3: no
- v8base_180_v2/20 FQ-T: +0.6 [-1.4, +2.6], McNemar p=0.7011, 90% CI [-1.0, +2.2]
- v8base_180_v2/20 FQ-G: +7.2 [+3.2, +11.2], McNemar p=0.0007, 90% CI [+3.8, +10.6]
- v8base_180_v2/20 Q-FQ: -7.0 [-11.0, -3.0], McNemar p=0.0008, 90% CI [-10.4, -3.8]
- v8base_180_v2/30 FQ-F: +0.2 [-1.8, +2.2], McNemar p=1.0000, 90% CI [-1.6, +2.0], within +/-3: yes
- v8base_180_v2/30 FQ-T: +0.4 [-1.8, +2.4], McNemar p=0.8555, 90% CI [-1.4, +2.2]
- v8base_180_v2/30 FQ-G: +7.2 [+3.4, +11.2], McNemar p=0.0006, 90% CI [+4.0, +10.4]
- v8base_180_v2/30 Q-FQ: -5.8 [-9.8, -1.8], McNemar p=0.0070, 90% CI [-9.2, -2.4]
- v8anchor/30 FQ-F: +1.8 [-0.2, +4.0], McNemar p=0.1360, 90% CI [+0.0, +3.6], within +/-3: no
- v8anchor/30 FQ-T: +2.0 [+0.0, +4.0], McNemar p=0.0872, 90% CI [+0.4, +3.8]
- v8anchor/30 FQ-G: +7.8 [+3.8, +11.8], McNemar p=0.0002, 90% CI [+4.4, +11.2]
- v8anchor/30 Q-FQ: -6.8 [-10.8, -2.8], McNemar p=0.0015, 90% CI [-10.2, -3.4]

## Stored KV size (payload with scales; 'capped' is hypothetical, keeping only the last 512 local tokens)

| Arm | bytes/token | x G | MiB at 2048 | MiB at 2048 capped | mean MiB on F traces | mean MiB capped |
|---|---|---|---|---|---|---|
| G | 16384 | 1.00 | 32.00 | 32.00 | 32.66 | 32.66 |
| Q | 5632 | 0.34 | 11.00 | 11.00 | 11.23 | 11.23 |
| F | 57344 | 3.50 | 112.00 | 52.00 | 114.29 | 52.66 |
| FQ | 17152 | 1.05 | 33.50 | 16.62 | 34.19 | 16.85 |
| F8 | 30464 | 1.86 | 59.50 | 27.62 | 60.72 | 27.97 |

Prefix length over F traces: mean 2090, max 2110 tokens.

## tab:p3  Dose response (accuracy % on the sweep's questions; recovery = (X-G)/(F-G))

| Checkpoint | n | G | +layer 22 | Subset A | Tail B | F | Summary effect: L22-G | recovery L22/A/B |
|---|---|---|---|---|---|---|---|---|
| v8/180 | n/a | | | | | | | |
| v8base/180 | n/a | | | | | | | |
| v8base_180_v2/10 | n/a | | | | | | | |
| v8base_180_v2/20 | n/a | | | | | | | |
| v8base_180_v2/30 | n/a | | | | | | | |
| v8anchor/30 | n/a | | | | | | | |

## tab:p4  LoCoMo, primary metric ans_f1 on answerable questions (x100), conversation-clustered CI

| Checkpoint | T | G-F | Q-G | F-T |
|---|---|---|---|---|
| v8/180 | n/a | n/a | n/a | n/a |
| v8base/180 | n/a | n/a | n/a | n/a |
| v8base_180_v2/10 | n/a | n/a | n/a | n/a |
| v8base_180_v2/20 | n/a | n/a | n/a | n/a |
| v8base_180_v2/30 | n/a | n/a | n/a | n/a |
| v8anchor/30 | n/a | n/a | n/a | n/a |

## tab:p5  Frozen base weights

| Metric | T | F | G | Q |
|---|---|---|---|---|
| Accuracy (%) | 44.8 | 44.6 | 40.4 | 40.8 |
| Answerable accuracy (%) | 42.34 | 42.13 | 37.45 | 38.09 |
| Correct abstentions | 25/30 | 25/30 | 26/30 | 25/30 |
| False abstention (%) | 30.43 | 30.64 | 36.17 | 34.68 |

## tab:p6  Q minus T on saved outputs

| Checkpoint | Delta | 95% paired CI | Second judge Delta | Matched-abstention Delta | Answerable Delta [CI] | McNemar p all / answerable | Kappa | n neither refused | Equal-abstention bounds |
|---|---|---|---|---|---|---|---|---|---|
| v8/180 | -9.0 | [-13.0, -5.2] | -8.0 [-11.6, -4.6] | -7.7 [-11.7, -3.6] | -7.0 [-10.9, -3.2] | 1.6e-05 / 0.00061 | 0.817 | 418 | [-11.1, -7.0] |
| v8base/180 | -5.6 | [-10.0, -1.2] | -5.4 [-9.4, -1.4] | -4.6 [-9.5, +0.0] | -2.6 [-7.0, +1.9] | 0.019 / 0.3 | 0.807 | 411 | [-12.3, -2.6] |
| v8base_180_v2/10 | -6.2 | [-10.4, -2.0] | -5.6 [-9.2, -2.0] | -4.1 [-8.5, +0.5] | -2.8 [-6.8, +1.3] | 0.0057 / 0.23 | 0.802 | 414 | [-10.9, -2.8] |
| v8base_180_v2/20 | -6.4 | [-10.6, -2.4] | -6.0 [-9.4, -2.4] | -4.4 [-8.6, -0.2] | -3.4 [-7.2, +0.6] | 0.0032 / 0.12 | 0.796 | 428 | [-9.4, -3.4] |
| v8base_180_v2/30 | -5.4 | [-9.4, -1.4] | -4.6 [-8.2, -1.0] | -4.0 [-8.2, +0.2] | -2.6 [-6.6, +1.5] | 0.014 / 0.26 | 0.792 | 425 | [-8.3, -2.6] |
| v8anchor/30 | -4.8 | [-8.8, -0.8] | -5.6 [-9.2, -2.2] | -2.7 [-6.8, +1.4] | -2.3 [-6.2, +1.5] | 0.024 / 0.29 | 0.824 | 439 | [-8.1, -2.3] |

## Warnings

None.
