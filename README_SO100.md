# RLVR-World for SO-100 Track Robot

This fork adapts RLVR-World for training on SO-100 Track robot demonstrations.

## Quick Start

### 1. Prerequisites
- Access to university cluster (namespace: `pgr25florent`)
- Docker image pushed: `docker.io/fkgsoftware/rlvr-so100:v1`

### 2. Convert Data (Run Once)
```bash
oc create -f k8s/rlvr-so100-convert.yaml
oc logs -f <pod-name> -n pgr25florent
```

### 3. Train Model
```bash
oc create -f k8s/rlvr-so100-train.yaml
oc logs -f <pod-name> -n pgr25florent
```

### 4. Run Inference
```bash
python scripts/inference_so100.py \
    --checkpoint /data/rlvr_runs/so100_exp/checkpoint_50000 \
    --action-ranges configs/so100_action_ranges.pth
```

## Key Changes from Original RLVR-World

| Parameter | Original | SO-100 |
|-----------|----------|--------|
| `action_dim` | 13 | 7 |
| `max_prompt_length` | 1333 | 1309 |
| `max_response_length` | 651 | 610 |
| Action format | RT-1 (base+ee+terminate) | EE pose only |

## Action Space

| Index | Name | Description |
|-------|------|-------------|
| 0 | ee_x | End-effector X position |
| 1 | ee_y | End-effector Y position |
| 2 | ee_z | End-effector Z position |
| 3 | rot_x | Rotation axis-angle X |
| 4 | rot_y | Rotation axis-angle Y |
| 5 | rot_z | Rotation axis-angle Z |
| 6 | gripper | Gripper state |

## File Structure

```
RLVR-World/
├── scripts/
│   ├── convert_lerobot_to_npz.py    # Data conversion
│   ├── validate_npz_data.py         # Data validation
│   ├── create_action_ranges_pth.py  # Action ranges generator
│   ├── inference_so100.py           # Inference script
│   └── train_so100.sh              # Training launcher
├── vid_wm/
│   ├── configs/
│   │   └── so100_action_ranges.pth  # Action normalization ranges
│   └── verl/verl/trainer/config/
│       └── so100_ppo_trainer.yaml   # PPO trainer config
├── k8s/
│   ├── rlvr-so100-convert.yaml      # Data conversion job
│   ├── rlvr-so100-train.yaml        # Training job
│   └── submit.sh                    # Job submission helper
└── docker/
    ├── Dockerfile.rlvr-so100        # Docker build file
    └── build.sh                     # Build script
```

## Troubleshooting

### Out of Memory
Reduce batch size in `k8s/rlvr-so100-train.yaml`:
```
--batch_size 2
--gradient_accumulation_steps 8
```

### Data Conversion Errors
Check that the input path is correct:
```bash
ls /mnt/datasets/letrack/so_track_cube_swap/lerobot_pick_cube_v2_offset/
```

### Training Diverges
Check action ranges are computed correctly:
```python
import torch
r = torch.load('configs/so100_action_ranges.pth')
print(r)  # Should have reasonable min/max values
```

## Appendix: Quick Reference

### Cluster Commands
```bash
oc create -f k8s/rlvr-so100-train.yaml    # Submit job
oc get pods -n pgr25florent                # List pods
oc logs -f <pod-name> -n pgr25florent      # View logs
oc delete job <job-name> -n pgr25florent   # Delete job
```

### Key Formulas
```
max_prompt_length  = 4 * (320 + action_dim) + 1 = 4 * 327 + 1 = 1309
max_response_length = 7 * (80 + action_dim) + 1 = 7 *  87 + 1 = 610
```

### Action Normalization
```python
# Discretize (training)
normalized = (action - min) / (max - min + 1e-8)
token = clip(floor(normalized * 256), 0, 255)

# De-discretize (inference)
normalized = token / 256.0
action = normalized * (max - min) + min
```
