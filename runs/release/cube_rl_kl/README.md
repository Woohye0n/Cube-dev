# Cube-RL-KL

Cube-RL-KL is Cube-VL (the Cube 3D CT and MRI encoder connected to Qwen3.5-4B) further trained with group relative policy optimization (GRPO) for 3D radiology report generation: the reward scores the findings the model lists against the reference, and a KL penalty keeps the policy close to Cube-VL. The architecture, the vision settings (`cube_vl_args.json`) and the CT / MRI preprocessing (`preprocess.py`) are Cube-VL's; this repository holds all 4.43B parameters as fp32 weights in safetensors shards.
