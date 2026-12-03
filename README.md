# Final Project — Multi-Agent Clinical Recommendation Ecosystem (Group 7)

Multi-Agent Learning system for clinical treatment recommendation on the **UCI ML Drug Review Dataset** (`215,063` patient reviews), integrating techniques from **Workshops 1–6** of the *Machine Learning* course (*Term 2026-III, Universidad Distrital Francisco José de Caldas*).

---

## Architecture and Workshop Integration (W1–W6)

| Workshop | Repository Module | Role in the Multi-Agent Ecosystem |
| :--- | :--- | :--- |
| **W1: Baseline Models** | `src/models/baselines.py` | Heuristic policies (`RandomPolicyBaseline`, `ClinicalPopularityBaseline`, `MatrixFactorizationBaseline`) as quantitative reference points for RL improvement. |
| **W2: Deep Learning** | `src/models/collaborative.py`, `src/agents/` | Deep neural networks for clinical perception, collaborative filtering, and value/policy estimation. |
| **W3: Reinforcement Learning** | `src/agents/`, `src/environment/` | 3 recommender agents using Dueling Double DQN and Actor-Critic (A2C) + 1 Quality Evaluator Agent using neural Q-learning. |
| **W4: Autoencoders** | `src/models/autoencoder.py` | `StandardAutoencoder` and `VariationalAutoencoder` (64-D $\to$ 16-D) for latent patient and drug representations in the Content Agent. |
| **W5: Generative Models** | `src/models/gan.py` | `ConditionalGenerator` (`cGAN`) to generate synthetic adverse-risk profiles, augment training, and evaluate robustness. |
| **W6: Medical Domain** | `src/data/medical_preprocessing.py`, `src/data/medical_metrics.py` | Leakage-free 64-D preprocessing, modeling of efficacy (`rating >= 7`), adverse risk (`rating <= 3`), adherence, and therapeutic diversity. |

### System Agents
1. **`ContentRecommenderAgent`** (`src/agents/content_agent.py`): Uses the Autoencoder (W4) + Dueling Double DQN (W3) over latent patient–drug similarity and novelty.
2. **`CollaborativeRecommenderAgent`** (`src/agents/collaborative_agent.py`): Uses collaborative filtering signals, pharmacological priors, and popularity + Dueling Double DQN (W3).
3. **`ContextAwareRecommenderAgent`** (`src/agents/context_agent.py`): Uses a clinical MLP over the 64-D profile and trajectory context + Actor-Critic (A2C) with entropy regularization.
4. **`QualityEvaluatorAgent`** (`src/agents/quality_evaluator_agent.py`): Coordinates competition among the 3 recommenders, evaluates their proposals, and selects the final recommendation balancing efficacy, diversity (anti-filter-bubble), and clinical safety.

---

## Repository Structure

```text
Final_Proyect_Machine_Learning/
├── src/
│   ├── config.py                     # Random seeds and documented hyperparameters
│   ├── data/
│   │   ├── medical_preprocessing.py  # Leakage-free 64-D pipeline (UCI Drug Review)
│   │   └── medical_metrics.py        # Clinical metrics, ECE calibration, and fairness
│   ├── models/
│   │   ├── autoencoder.py            # StandardAutoencoder & VariationalAutoencoder (W4)
│   │   ├── gan.py                    # Vanilla GAN, WGAN-GP, and cGAN (W5)
│   │   ├── collaborative.py          # BiasedMatrixFactorization & HybridNeuMF (W2)
│   │   └── baselines.py              # Classical reference heuristics (W1)
│   ├── environment/
│   │   └── clinical_rec_env.py       # Multi-agent clinical recommendation Gymnasium environment
│   ├── agents/
│   │   ├── base_agent.py             # Base interface and shared ReplayBuffer
│   │   ├── content_agent.py          # Agent 1: Content-Based (AE + D3QN)
│   │   ├── collaborative_agent.py    # Agent 2: Collaborative (CF + D3QN)
│   │   ├── context_agent.py          # Agent 3: Context-Aware (Actor-Critic)
│   │   └── quality_evaluator_agent.py # Agent 4: Quality Evaluator & Coordinator
│   ├── train.py                      # Multi-agent training loop (W1–W6)
│   └── evaluate.py                   # Comprehensive evaluation, ablation (--ablation), GAN robustness, and figures
├── notebooks/
│   ├── colab_training.ipynb          # Ready-to-run Google Colab training notebook (T4 GPU)
│   └── demo_live.ipynb               # Step-by-step live demonstration / video notebook
├── tests/
│   └── test_multiagent_system.py     # Unit and integration tests
├── checkpoints/                      # Trained checkpoints (`multiagent_best.pt`)
├── runs/                             # Training history, metrics, and figures
├── data/                             # Local caches or splits
├── requirements.txt
└── README.md
```

---

## Setup and Reproduction

### Local Execution
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run unit and integration tests
pytest tests/test_multiagent_system.py -v

# 2. Train the multi-agent ecosystem (reproducible with --seed 42)
python -m src.train --episodes 1200 --ae-epochs 12 --gan-epochs 15 --seed 42

# 3. Evaluate on the held-out test set and generate figures
python -m src.evaluate --episodes 300

# 4. Run ablation study (no Router RL, no cGAN W5, no AE W4, no RL W1)
python -m src.evaluate --ablation --train-episodes 1200 --episodes 300
```

### Google Colab Execution (Recommended for T4 GPU)
Open [notebooks/colab_training.ipynb](notebooks/colab_training.ipynb) in Google Colab, select a **T4 GPU** runtime, and run all cells. The notebook automatically downloads the dataset from Kaggle (`kagglehub`), executes the test suite, trains the system, generates all figures, and backs up artifacts to Google Drive.
