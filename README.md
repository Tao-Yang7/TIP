
## Installation

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

## Training

### Stage 1: Warm-up Training

```bash
python warmup.py --config your_config.yaml
```

### Stage 2: Joint Training

```bash
python train.py --config your_config.yaml
```
