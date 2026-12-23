# Fresh angles: five cheap checks

Script: `research/fresh_angles.py`. nDCG@10 on viewers the model was not trained on (5 folds, 3 seeds); intervals are over viewers. Settings are fixed, not tuned here.

Known flaw: in the "10 questions" tables, the `"no" counts too` rows are unfairly low, because a hidden like that gets asked about is answered "no".

## picks

### small: number of picks (viewers with 15+ likes)

| | score | minus popularity, 95% CI | per seed |
|---|---|---|---|
| popularity | 0.373 | +0.000 [+0.000, +0.000] | 0.374 0.377 0.370 |
| content (5 nearest), 1 picks | 0.083 | -0.291 [-0.320, -0.263] | 0.085 0.086 0.076 |
| content (5 nearest), 2 picks | 0.117 | -0.257 [-0.285, -0.228] | 0.115 0.127 0.108 |
| content (5 nearest), 3 picks | 0.136 | -0.237 [-0.266, -0.208] | 0.133 0.146 0.129 |
| content (5 nearest), 5 picks | 0.162 | -0.212 [-0.239, -0.182] | 0.162 0.170 0.152 |
| content (5 nearest), 10 picks | 0.196 | -0.177 [-0.207, -0.145] | 0.198 0.201 0.190 |
| EASE, 1 picks | 0.250 | -0.124 [-0.147, -0.100] | 0.267 0.238 0.244 |
| EASE, 2 picks | 0.316 | -0.058 [-0.081, -0.036] | 0.335 0.302 0.310 |
| EASE, 3 picks | 0.352 | -0.022 [-0.042, -0.002] | 0.368 0.343 0.344 |
| EASE, 5 picks | 0.402 | +0.029 [+0.010, +0.048] | 0.407 0.407 0.392 |
| EASE, 10 picks | 0.466 | +0.093 [+0.073, +0.114] | 0.464 0.471 0.464 |
| EASE + content, 1 picks | 0.218 | -0.155 [-0.180, -0.130] | 0.241 0.200 0.213 |
| EASE + content + popularity, 1 picks | 0.358 | -0.016 [-0.030, -0.002] | 0.367 0.344 0.361 |
| EASE + content, 2 picks | 0.299 | -0.075 [-0.098, -0.052] | 0.314 0.292 0.291 |
| EASE + content + popularity, 2 picks | 0.406 | +0.033 [+0.020, +0.046] | 0.417 0.406 0.395 |
| EASE + content, 3 picks | 0.354 | -0.020 [-0.041, +0.000] | 0.369 0.347 0.345 |
| EASE + content + popularity, 3 picks | 0.426 | +0.052 [+0.042, +0.063] | 0.435 0.424 0.417 |
| EASE + content, 5 picks | 0.413 | +0.040 [+0.019, +0.058] | 0.418 0.414 0.407 |
| EASE + content + popularity, 5 picks | 0.439 | +0.066 [+0.056, +0.076] | 0.443 0.446 0.429 |
| EASE + content, 10 picks | 0.489 | +0.116 [+0.097, +0.134] | 0.490 0.494 0.484 |
| EASE + content + popularity, 10 picks | 0.458 | +0.084 [+0.074, +0.095] | 0.456 0.462 0.454 |

### 1m: number of picks (viewers with 15+ likes)

| | score | minus popularity, 95% CI | per seed |
|---|---|---|---|
| popularity | 0.403 | +0.000 [+0.000, +0.000] | 0.403 0.405 0.401 |
| content (5 nearest), 1 picks | 0.109 | -0.294 [-0.302, -0.286] | 0.109 0.109 0.107 |
| content (5 nearest), 2 picks | 0.134 | -0.268 [-0.276, -0.260] | 0.135 0.134 0.134 |
| content (5 nearest), 3 picks | 0.150 | -0.253 [-0.261, -0.244] | 0.154 0.149 0.148 |
| content (5 nearest), 5 picks | 0.165 | -0.238 [-0.247, -0.230] | 0.168 0.165 0.162 |
| content (5 nearest), 10 picks | 0.191 | -0.211 [-0.221, -0.203] | 0.192 0.188 0.193 |
| EASE, 1 picks | 0.298 | -0.104 [-0.112, -0.097] | 0.298 0.302 0.294 |
| EASE, 2 picks | 0.348 | -0.055 [-0.062, -0.048] | 0.349 0.350 0.344 |
| EASE, 3 picks | 0.383 | -0.020 [-0.027, -0.013] | 0.384 0.384 0.381 |
| EASE, 5 picks | 0.431 | +0.028 [+0.021, +0.035] | 0.433 0.432 0.427 |
| EASE, 10 picks | 0.498 | +0.095 [+0.089, +0.103] | 0.499 0.499 0.496 |
| EASE + content, 1 picks | 0.291 | -0.112 [-0.119, -0.105] | 0.290 0.295 0.287 |
| EASE + content + popularity, 1 picks | 0.381 | -0.022 [-0.027, -0.017] | 0.379 0.385 0.378 |
| EASE + content, 2 picks | 0.345 | -0.058 [-0.065, -0.051] | 0.345 0.349 0.340 |
| EASE + content + popularity, 2 picks | 0.416 | +0.014 [+0.009, +0.018] | 0.417 0.420 0.412 |
| EASE + content, 3 picks | 0.381 | -0.022 [-0.028, -0.015] | 0.383 0.381 0.378 |
| EASE + content + popularity, 3 picks | 0.437 | +0.034 [+0.030, +0.039] | 0.438 0.439 0.434 |
| EASE + content, 5 picks | 0.428 | +0.025 [+0.019, +0.033] | 0.430 0.430 0.424 |
| EASE + content + popularity, 5 picks | 0.465 | +0.063 [+0.058, +0.067] | 0.467 0.467 0.462 |
| EASE + content, 10 picks | 0.498 | +0.095 [+0.088, +0.102] | 0.498 0.498 0.497 |
| EASE + content + popularity, 10 picks | 0.496 | +0.093 [+0.089, +0.097] | 0.495 0.498 0.494 |

## exam

### small: 10 questions

| | score | minus ask nothing, 95% CI | per seed |
|---|---|---|---|
| ask nothing (popularity) | 0.265 | +0.000 [+0.000, +0.000] | 0.263 0.257 0.276 |
| random films, likes only (EASE) | 0.254 | -0.011 [-0.018, -0.005] | 0.252 0.252 0.258 |
| random films, "no" counts too | 0.267 | +0.001 [-0.003, +0.006] | 0.261 0.264 0.274 |
| most popular films, likes only (EASE) | 0.282 | +0.017 [+0.009, +0.025] | 0.284 0.275 0.288 |
| most popular films, "no" counts too | 0.190 | -0.075 [-0.094, -0.056] | 0.196 0.190 0.184 |
| most informative films, likes only (EASE) | 0.275 | +0.010 [-0.000, +0.021] | 0.279 0.268 0.279 |
| most informative films, "no" counts too | 0.232 | -0.033 [-0.048, -0.017] | 0.228 0.236 0.233 |
| personal follow-ups, likes only (EASE) | 0.276 | +0.011 [+0.002, +0.020] | 0.273 0.273 0.284 |

Questions answered "liked it", of 10: random films 0.2, most popular films 1.6, most informative films 1.4, personal follow-ups 1.7

### 1m: 10 questions

| | score | minus ask nothing, 95% CI | per seed |
|---|---|---|---|
| ask nothing (popularity) | 0.306 | +0.000 [+0.000, +0.000] | 0.307 0.309 0.303 |
| random films, likes only (EASE) | 0.278 | -0.028 [-0.032, -0.026] | 0.275 0.285 0.273 |
| random films, "no" counts too | 0.314 | +0.008 [+0.006, +0.009] | 0.316 0.318 0.308 |
| most popular films, likes only (EASE) | 0.317 | +0.010 [+0.007, +0.014] | 0.316 0.316 0.318 |
| most popular films, "no" counts too | 0.208 | -0.098 [-0.105, -0.092] | 0.207 0.209 0.208 |
| most informative films, likes only (EASE) | 0.307 | +0.001 [-0.003, +0.004] | 0.307 0.304 0.309 |
| most informative films, "no" counts too | 0.247 | -0.059 [-0.064, -0.054] | 0.245 0.251 0.246 |
| personal follow-ups, likes only (EASE) | 0.300 | -0.006 [-0.010, -0.003] | 0.302 0.299 0.298 |

Questions answered "liked it", of 10: random films 0.4, most popular films 2.0, most informative films 1.7, personal follow-ups 1.9

## fame

### small: top 10% most liked

| | score | minus content, 95% CI | per seed |
|---|---|---|---|
| popularity | 0.289 | +0.053 [+0.030, +0.077] | 0.288 0.279 0.299 |
| random | 0.143 | -0.092 [-0.110, -0.076] | 0.140 0.139 0.150 |
| content (5 nearest) | 0.236 | +0.000 [+0.000, +0.000] | 0.244 0.233 0.230 |
| EASE | 0.432 | +0.198 [+0.176, +0.219] | 0.450 0.418 0.429 |
| EASE + content | 0.442 | +0.206 [+0.187, +0.224] | 0.456 0.432 0.439 |

### small: next 30%

| | score | minus content, 95% CI | per seed |
|---|---|---|---|
| popularity | 0.056 | -0.036 [-0.054, -0.021] | 0.050 0.055 0.061 |
| random | 0.031 | -0.062 [-0.076, -0.048] | 0.033 0.027 0.033 |
| content (5 nearest) | 0.098 | +0.000 [+0.000, +0.000] | 0.097 0.102 0.095 |
| EASE | 0.171 | +0.076 [+0.056, +0.095] | 0.177 0.165 0.173 |
| EASE + content | 0.190 | +0.092 [+0.077, +0.109] | 0.186 0.187 0.198 |

### small: least liked 60%

| | score | minus content, 95% CI | per seed |
|---|---|---|---|
| popularity | 0.018 | -0.048 [-0.070, -0.028] | 0.022 0.021 0.011 |
| random | 0.014 | -0.053 [-0.074, -0.033] | 0.013 0.020 0.009 |
| content (5 nearest) | 0.071 | +0.000 [+0.000, +0.000] | 0.082 0.069 0.063 |
| EASE | 0.044 | -0.021 [-0.050, +0.006] | 0.030 0.065 0.035 |
| EASE + content | 0.076 | +0.008 [-0.007, +0.023] | 0.100 0.070 0.061 |

### 1m: top 10% most liked

| | score | minus content, 95% CI | per seed |
|---|---|---|---|
| popularity | 0.387 | +0.049 [+0.042, +0.057] | 0.390 0.387 0.383 |
| random | 0.339 | +0.001 [-0.005, +0.008] | 0.339 0.340 0.337 |
| content (5 nearest) | 0.337 | +0.000 [+0.000, +0.000] | 0.338 0.336 0.337 |
| EASE | 0.533 | +0.197 [+0.190, +0.203] | 0.536 0.531 0.532 |
| EASE + content | 0.534 | +0.198 [+0.192, +0.204] | 0.537 0.533 0.533 |

### 1m: next 30%

| | score | minus content, 95% CI | per seed |
|---|---|---|---|
| popularity | 0.120 | -0.051 [-0.057, -0.045] | 0.120 0.115 0.124 |
| random | 0.118 | -0.053 [-0.059, -0.048] | 0.114 0.125 0.116 |
| content (5 nearest) | 0.172 | +0.000 [+0.000, +0.000] | 0.171 0.173 0.173 |
| EASE | 0.337 | +0.164 [+0.158, +0.169] | 0.337 0.336 0.337 |
| EASE + content | 0.337 | +0.165 [+0.159, +0.170] | 0.337 0.337 0.338 |

### 1m: least liked 60%

| | score | minus content, 95% CI | per seed |
|---|---|---|---|
| popularity | 0.078 | -0.019 [-0.026, -0.011] | 0.076 0.077 0.083 |
| random | 0.043 | -0.059 [-0.066, -0.051] | 0.039 0.044 0.045 |
| content (5 nearest) | 0.105 | +0.000 [+0.000, +0.000] | 0.106 0.102 0.105 |
| EASE | 0.238 | +0.132 [+0.124, +0.141] | 0.234 0.236 0.244 |
| EASE + content | 0.240 | +0.134 [+0.125, +0.142] | 0.236 0.239 0.246 |

## transfer

### viewers from small, 427 shared films (other group: 1m)

| | score | minus EASE, own group, 95% CI | per seed |
|---|---|---|---|
| content (5 nearest) | 0.121 | -0.274 [-0.298, -0.248] | 0.123 0.117 0.122 |
| popularity, own group | 0.327 | -0.068 [-0.084, -0.050] | 0.320 0.339 0.322 |
| popularity, other group | 0.304 | -0.091 [-0.110, -0.073] | 0.297 0.311 0.304 |
| EASE, own group | 0.395 | +0.000 [+0.000, +0.000] | 0.385 0.399 0.401 |
| EASE, other group | 0.363 | -0.032 [-0.050, -0.015] | 0.368 0.353 0.367 |

### viewers from 1m, 427 shared films (other group: small)

| | score | minus EASE, own group, 95% CI | per seed |
|---|---|---|---|
| content (5 nearest) | 0.152 | -0.279 [-0.284, -0.274] | 0.149 0.154 0.152 |
| popularity, own group | 0.305 | -0.125 [-0.131, -0.120] | 0.306 0.304 0.306 |
| popularity, other group | 0.271 | -0.159 [-0.165, -0.154] | 0.272 0.270 0.271 |
| EASE, own group | 0.431 | +0.000 [+0.000, +0.000] | 0.431 0.429 0.432 |
| EASE, other group | 0.342 | -0.088 [-0.092, -0.084] | 0.343 0.342 0.342 |

## pairs

### small: both viewers, average

| | score | minus average score, 95% CI | per seed |
|---|---|---|---|
| only the first viewer's list | 0.269 | -0.038 [-0.046, -0.029] | 0.269 0.265 0.271 |
| average score | 0.305 | +0.000 [+0.000, +0.000] | 0.310 0.299 0.308 |
| least misery (lower score) | 0.259 | -0.045 [-0.052, -0.038] | 0.259 0.261 0.256 |
| rank vote (fusion) | 0.282 | -0.022 [-0.028, -0.017] | 0.283 0.281 0.283 |
| popularity | 0.253 | -0.053 [-0.064, -0.043] | 0.246 0.250 0.264 |

### small: the less happy viewer

| | score | minus average score, 95% CI | per seed |
|---|---|---|---|
| only the first viewer's list | 0.121 | -0.060 [-0.070, -0.050] | 0.117 0.123 0.122 |
| average score | 0.181 | +0.000 [+0.000, +0.000] | 0.185 0.176 0.181 |
| least misery (lower score) | 0.139 | -0.040 [-0.048, -0.033] | 0.139 0.135 0.145 |
| rank vote (fusion) | 0.158 | -0.021 [-0.027, -0.015] | 0.158 0.155 0.162 |
| popularity | 0.126 | -0.058 [-0.069, -0.047] | 0.120 0.126 0.132 |

### 1m: both viewers, average

| | score | minus average score, 95% CI | per seed |
|---|---|---|---|
| only the first viewer's list | 0.306 | -0.044 [-0.047, -0.042] | 0.306 0.307 0.305 |
| average score | 0.350 | +0.000 [+0.000, +0.000] | 0.352 0.352 0.346 |
| least misery (lower score) | 0.311 | -0.040 [-0.042, -0.037] | 0.311 0.313 0.310 |
| rank vote (fusion) | 0.333 | -0.017 [-0.019, -0.015] | 0.334 0.334 0.332 |
| popularity | 0.295 | -0.057 [-0.061, -0.053] | 0.296 0.295 0.293 |

### 1m: the less happy viewer

| | score | minus average score, 95% CI | per seed |
|---|---|---|---|
| only the first viewer's list | 0.155 | -0.080 [-0.083, -0.076] | 0.153 0.157 0.155 |
| average score | 0.234 | +0.000 [+0.000, +0.000] | 0.235 0.237 0.230 |
| least misery (lower score) | 0.195 | -0.040 [-0.043, -0.037] | 0.195 0.199 0.191 |
| rank vote (fusion) | 0.214 | -0.020 [-0.023, -0.018] | 0.214 0.216 0.212 |
| popularity | 0.171 | -0.065 [-0.069, -0.061] | 0.172 0.168 0.171 |

Data: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4: 19. https://doi.org/10.1145/2827872
