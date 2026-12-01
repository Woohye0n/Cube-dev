# Cube-VL

Cube-VL is a 3D CT and MRI vision-language model that connects the Cube encoder to Qwen3.5-4B: each volume enters the LLM as a thumbnail of the whole scan, summarized into 64 tokens by a Q-Former, plus 2 mm tiles merged into one token per 32 mm cell, placed with 3D M-RoPE positions. All 4.43B parameters were fine-tuned for 3D radiology report generation and visual question answering. This repository holds the fp32 weights in safetensors shards, with the vision settings in `cube_vl_args.json` and the CT / MRI preprocessing in `preprocess.py`.
