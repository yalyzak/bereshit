# PPO

A Proximal Policy Optimization (PPO) reinforcement learning addon for the Bereshit physics and simulation engine.

## Installation

### 1. Clone Bereshit

```bash
git clone https://github.com/yalyzak/bereshit.git
cd bereshit
```

### 2. Clone BereshitCore

From inside the `bereshit` directory, run:

```bash
git clone https://github.com/yalyzak/bereshitCore.git
```

### 3. Clone the PPO addon

Clone PPO into the `addons` directory:

```bash
git clone https://github.com/yalyzak/PPO.git addons/PPO
```

### 4. Install dependencies

From the root of the `bereshit` repository, install the requirements for all three repositories using the same Python environment:

```bash
python -m pip install -r addons/PPO/requirements.txt
```

## Directory structure

After installation, your project should have the following structure:

```text
bereshit/
├── requirements.txt
├── bereshitCore/
│   └── requirements.txt
└── addons/
    └── PPO/
        ├── requirements.txt
        ├── PPO.py
        ├── essentials/
        └── examples/
```

## Related repositories

- [Bereshit](https://github.com/yalyzak/bereshit)
- [BereshitCore](https://github.com/yalyzak/bereshitCore)
