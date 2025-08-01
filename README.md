# MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression

This repository implements the MiniLM paper: "Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers" by Wang et al. (2020).

## Paper Summary

MiniLM introduces a novel knowledge distillation approach for compressing large pre-trained Transformers like BERT. The key innovations are:

1. **Deep Self-Attention Distillation**: Focus on distilling only the last layer of the teacher instead of layer-to-layer distillation
2. **Value-Relation Transfer**: Introduce scaled dot-product between values as additional knowledge 
3. **Teacher Assistant**: Bridge large size gaps between teacher and student models
4. **Task-Agnostic**: Pre-training distillation that works across downstream tasks

## Key Results Reproduced

Following the paper's experimental methodology, this implementation targets these results:

| Model | Params | SQuAD 2.0 F1 | GLUE Avg | Speedup |
|-------|--------|--------------|----------|---------|
| BERT-base | 109M | 76.8 | 81.5 | 1.0× |
| MiniLM-6L-768H | 66M | 76.4 | 80.4 | 2.0× |
| MiniLM-6L-384H | 22M | 72.4 | 81.9 | 5.3× |
| MiniLM-4L-384H | 19M | 69.4 | 80.0 | 7.8× |
| MiniLM-3L-384H | 17M | 66.2 | 78.1 | 10.1× |

## Implementation Highlights

### 1. Deep Self-Attention Distillation

```python
# Attention distribution transfer (Eq. 6)
attention_loss = kl_divergence(student_attention, teacher_attention)

# Value-relation transfer (Eq. 7-9)  
teacher_value_relation = softmax(V_teacher @ V_teacher.T / sqrt(d_k))
student_value_relation = softmax(V_student @ V_student.T / sqrt(d_k))
value_loss = kl_divergence(student_value_relation, teacher_value_relation)

# Total loss (Eq. 10)
total_loss = attention_loss + value_loss
```

### 2. Teacher Assistant Mechanism

For students with ≤ 1/2 layers and ≤ 1/2 hidden size of teacher:
1. First distill teacher → teacher assistant (same layers, student hidden size)
2. Then distill teacher assistant → final student

### 3. Flexible Architecture

Unlike previous methods, MiniLM allows:
- Arbitrary number of student layers (no layer mapping needed)
- Arbitrary hidden dimensions (value relations handle size differences)
- No additional linear transformation parameters

## Installation

```bash
git clone <repository>
cd minilm
pip install -r requirements.txt
```

## Usage

### Training MiniLM Models

Train the main 6-layer 768-dimension model:
```bash
python experiments/train_minilm.py --config configs/minilm_6_768.json
```

Train smaller models with teacher assistant:
```bash
python experiments/train_minilm.py --config configs/minilm_6_384.json
python experiments/train_minilm.py --config configs/minilm_4_384.json  
python experiments/train_minilm.py --config configs/minilm_3_384.json
```

### Evaluation Only

Run evaluation on pre-trained models:
```bash
python experiments/train_minilm.py --config configs/minilm_6_768.json --eval_only
```

### Custom Configuration

Create custom model configurations:
```json
{
  "student_config": {
    "hidden_size": 768,
    "num_layers": 6,
    "num_attention_heads": 12,
    "intermediate_size": 3072
  },
  "training": {
    "learning_rate": 5e-4,
    "warmup_steps": 4000,
    "batch_size": 32
  }
}
```

## Project Structure

```
minilm/
├── src/
│   ├── model.py              # MiniLM Transformer architecture
│   ├── distillation.py       # Deep self-attention distillation
│   ├── trainer.py            # Training logic and teacher assistant
│   └── evaluation.py         # SQuAD and GLUE evaluation
├── experiments/
│   └── train_minilm.py       # Main training script
├── configs/
│   ├── minilm_6_768.json     # 6-layer 768-dim config
│   ├── minilm_6_384.json     # 6-layer 384-dim config  
│   ├── minilm_4_384.json     # 4-layer 384-dim config
│   └── minilm_3_384.json     # 3-layer 384-dim config
└── requirements.txt
```

## Methodology Details

### Self-Attention Distribution Transfer

Following Equation (6) in the paper:
```
L_AT = (1 / (A_h * |x|)) * ∑∑ D_KL(A^T_{L,a,t} || A^S_{M,a,t})
```

Where:
- `A^T_L` and `A^S_M` are attention distributions from teacher's last layer and student's last layer
- `A_h` is number of attention heads
- `|x|` is sequence length

### Self-Attention Value-Relation Transfer

Following Equations (7-9) in the paper:
```
VR^T_{L,a} = softmax(V^T_{L,a} ⊗ (V^T_{L,a})^T / √d_k)
VR^S_{M,a} = softmax(V^S_{M,a} ⊗ (V^S_{M,a})^T / √d_k)  
L_VR = (1 / (A_h * |x|)) * ∑∑ D_KL(VR^T_{L,a,t} || VR^S_{M,a,t})
```

### Training Hyperparameters

Following the paper's settings:
- **6L-768H**: LR=5e-4, batch=1024, steps=400k, warmup=4k
- **Smaller models**: LR=3e-4, batch=256, steps=400k, warmup=4k
- **Optimizer**: Adam(β1=0.9, β2=0.999), weight_decay=0.01
- **Schedule**: Linear warmup + linear decay

## Key Features

1. **Exact Paper Implementation**: Follows all equations and methodology precisely
2. **Multiple Architectures**: Supports all model sizes from paper
3. **Teacher Assistant**: Automatic teacher assistant training when needed
4. **Comprehensive Evaluation**: SQuAD 2.0 + GLUE benchmark evaluation
5. **Flexible Configuration**: JSON-based configuration system
6. **Reproducible Results**: Targets paper's reported performance

## Evaluation

The evaluation protocol follows the paper exactly:
- **SQuAD 2.0**: F1 and Exact Match scores
- **GLUE**: MNLI, SST-2, QNLI, CoLA, RTE, MRPC, QQP
- **Metrics**: Task-specific metrics as reported in paper
- **Comparison**: Direct comparison with paper's results

## Citation

```bibtex
@article{wang2020minilm,
  title={MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers},
  author={Wang, Wenhui and Wei, Furu and Dong, Li and Bao, Hangbo and Yang, Nan and Zhou, Ming},
  journal={arXiv preprint arXiv:2002.10957},
  year={2020}
}
```

## License

MIT License - see LICENSE file for details.