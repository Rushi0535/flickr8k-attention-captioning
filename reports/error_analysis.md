# Error Analysis

## Failure category summary

| Category | Baseline | Attention |
|---|---|---|
| degenerate_repetition | 511 (63.1%) | 421 (52.0%) |
| too_short | 0 (0.0%) | 0 (0.0%) |
| contains_unk | 74 (9.1%) | 113 (14.0%) |

## Top 5 improvements (attention over baseline)

### 3071676551_a65741e372.jpg (BLEU-4 diff: +1.0000)
- Baseline (BLEU-4=0.0000): a man in a blue shirt is jumping over a wave
- Attention (BLEU-4=1.0000): a surfer is riding a wave
- References:
  - a person rides the waves on a surfboard
  - a person surfing
  - a surfer is riding a wave
  - a surfer riding a large wave
  - a surfer riding a surfboard in rough seas

### 3525403875_7f95e0cbfe.jpg (BLEU-4 diff: +0.9622)
- Baseline (BLEU-4=0.0000): two dogs are playing in a field
- Attention (BLEU-4=0.9622): two dogs playing with a tennis ball in its mouth
- References:
  - one white dog is running with a tennis ball in his mouth while another dog jogs along
  - the two dogs one with a tennis ball in its mouth are running through tall grass
  - two dogs one holding a ball
  - two dogs playing with a ball
  - two dogs walking through grass with the white one carrying a yellow ball in mouth

### 2295894587_2fd8faf550.jpg (BLEU-4 diff: +0.8408)
- Baseline (BLEU-4=0.0001): two dogs are playing in the snow
- Attention (BLEU-4=0.8409): a white dog is running in the snow
- References:
  - a small white dog in the snow
  - a white dog is running through the snow
  - a white dog running across the snow
  - the white dog is hard to see in the snow as it runs payfully
  - white dog with mouth open running in the snow

### 1287073593_f3d2a62455.jpg (BLEU-4 diff: +0.8165)
- Baseline (BLEU-4=0.0000): a group of people are walking through a snow covered hill
- Attention (BLEU-4=0.8165): a group of dogs are pulling a sled through the snow
- References:
  - a group of dogs pull a person on a dog sled up a hill
  - dogsled rider pulled past flags on snowy hill
  - dogs pulling a sled in a sled race
  - five sled dogs are pulling a person on a sled through the snow
  - the man is mushing his dogs on a snow trail

### 3564148252_aa4cb36a32.jpg (BLEU-4 diff: +0.7953)
- Baseline (BLEU-4=0.0000): a man in a white shirt and a black dog with a white helmet
- Attention (BLEU-4=0.7953): a man on a motorcycle motorcycle
- References:
  - a man on a motorcycle touches his knee to the ground during a sharp turn
  - a motorcycle racer riding a yellow motorcycle
  - a person on a motorcycle
  - a yellow motorcycle and rider take a turn
  - the motorcycle rider in yellow and black is making a turn

## Top regressions (attention worse than baseline)

### 2964438493_413667c04a.jpg (BLEU-4 diff: -0.8091)
- Baseline (BLEU-4=0.8091): two dogs are playing in a field
- Attention (BLEU-4=0.0000): two dogs playing with a red toy
- References:
  - a tan dog plays with a white dog in a baby pool
  - two dogs are playing in a pool
  - two dogs are playing outside
  - two dogs wrestle in a kiddie pool
  - two yellow dogs play in a green plastic pool

### 421932359_edbf181f44.jpg (BLEU-4 diff: -0.7017)
- Baseline (BLEU-4=0.7017): a black and white dog is running through a grassy field
- Attention (BLEU-4=0.0000): a dog runs through the grass
- References:
  - a black and white dog is running towards the viewer
  - a brown and white dog is running across a brown field
  - a dog running through a field towards a camera
  - a dog with its ears up runs on brown grass
  - a white dog running on dirt

### 3148286846_40ae914172.jpg (BLEU-4 diff: -0.7014)
- Baseline (BLEU-4=0.7014): two children are playing in a pool
- Attention (BLEU-4=0.0000): a man and a woman wearing a yellow jacket is paddling down a yellow raft
- References:
  - two boys are sitting in a green kayak on the grass
  - two children are playing in a green boat on the grass
  - two children in green plastic boat on lawn
  - two children sit in a green vessel in a yard
  - two young boys are in a green kayak in the grass

### 2256218522_53b92bcbb2.jpg (BLEU-4 diff: -0.6382)
- Baseline (BLEU-4=0.6382): a black and white dog is running through a grassy field
- Attention (BLEU-4=0.0000): a dog running through a field
- References:
  - a black and white dog is running through the sand at a beach
  - a black and white dog playing in the sand
  - a dog bounding across the sandy landscape in front of people watching
  - a dog lunges across a beach
  - black dog running across dirt

### 3523471597_87e0bf3b21.jpg (BLEU-4 diff: -0.6340)
- Baseline (BLEU-4=0.6340): a man and a woman are standing in front of a building
- Attention (BLEU-4=0.0000): a group of people walking down a street
- References:
  - a couple are looking at an area map
  - a man and woman are standing in front of an art gallery looking at a map
  - tourists examine a sign
  - two people are reading a sign in front of a museum
  - two people read a sign in front of a museum

