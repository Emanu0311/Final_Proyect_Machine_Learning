# Proyecto Final — Ecosistema Multiagente de Recomendación Clínica (Equipo 7)

Sistema de Aprendizaje Multiagente para recomendación clínica de tratamientos sobre el **UCI ML Drug Review Dataset** (`215,063` reseñas de pacientes), integrando las técnicas de los **Talleres 1–6** del curso *Aprendizaje Automático (Semestre 2026-III, Universidad Distrital Francisco José de Caldas)*.

---

## Arquitectura e Integración de Talleres (T1–T6)

| Taller | Módulo en el Repositorio | Rol en el Ecosistema Multiagente |
| :--- | :--- | :--- |
| **T1: Modelos Base** | `src/models/baselines.py` | Políticas heurísticas (`RandomPolicyBaseline`, `ClinicalPopularityBaseline`, `MatrixFactorizationBaseline`) como referencia para cuantificar la mejora del RL. |
| **T2: Aprendizaje Profundo** | `src/models/collaborative.py`, `src/agents/` | Redes neuronales profundas para percepción clínica, filtrado colaborativo y estimación de valor/política. |
| **T3: Aprendizaje por Refuerzo** | `src/agents/`, `src/environment/` | 3 agentes recomendadores con Dueling Double DQN y Actor-Critic (A2C) + 1 Agente Evaluador de Calidad con Q-Learning neuronal. |
| **T4: Autoencoders** | `src/models/autoencoder.py` | `StandardAutoencoder` y `VariationalAutoencoder` (64-D $\to$ 16-D) para representaciones latentes de pacientes y fármacos en el Agente de Contenido. |
| **T5: Modelos Generativos** | `src/models/gan.py` | `ConditionalGenerator` (`cGAN`) para generar perfiles sintéticos de riesgo adverso, aumentar el entrenamiento y evaluar robustez. |
| **T6: Dominio Médico** | `src/data/medical_preprocessing.py`, `src/data/medical_metrics.py` | Preprocesamiento 64-D sin fuga de datos, modelado de eficacia (`rating >= 7`), riesgo adverso (`rating <= 3`), adherencia y diversidad terapéutica. |

### Agentes del Sistema
1. **`ContentRecommenderAgent`** (`src/agents/content_agent.py`): Usa el Autoencoder (T4) + Dueling Double DQN (T3) sobre similitud latente paciente–fármaco y novedad.
2. **`CollaborativeRecommenderAgent`** (`src/agents/collaborative_agent.py`): Usa señales de filtrado colaborativo, priores farmacológicos y popularidad + Dueling Double DQN (T3).
3. **`ContextAwareRecommenderAgent`** (`src/agents/context_agent.py`): Usa un MLP clínico sobre el perfil 64-D y el contexto de trayectoria + Actor-Critic (A2C) con regularización de entropía.
4. **`QualityEvaluatorAgent`** (`src/agents/quality_evaluator_agent.py`): Coordina la competencia entre los 3 recomendadores, juzga sus propuestas y selecciona la recomendación final equilibrando eficacia, diversidad (anti-burbuja de filtro) y seguridad clínica.

---

## Estructura del Repositorio

```text
Final_Proyect_Machine_Learning/
├── src/
│   ├── config.py                     # Semillas aleatorias e hiperparámetros documentados
│   ├── data/
│   │   ├── medical_preprocessing.py  # Pipeline 64-D sin fuga de datos (UCI Drug Review)
│   │   └── medical_metrics.py        # Métricas clínicas, calibración ECE y equidad
│   ├── models/
│   │   ├── autoencoder.py            # StandardAutoencoder & VariationalAutoencoder (T4)
│   │   ├── gan.py                    # Vanilla GAN, WGAN-GP y cGAN (T5)
│   │   ├── collaborative.py          # BiasedMatrixFactorization & HybridNeuMF (T2)
│   │   └── baselines.py              # Heurísticas clásicas de referencia (T1)
│   ├── environment/
│   │   └── clinical_rec_env.py       # Entorno Gymnasium multiagente de recomendación clínica
│   ├── agents/
│   │   ├── base_agent.py             # Interfaz base y ReplayBuffer compartido
│   │   ├── content_agent.py          # Agente 1: Basado en Contenido (AE + D3QN)
│   │   ├── collaborative_agent.py    # Agente 2: Colaborativo (CF + D3QN)
│   │   ├── context_agent.py          # Agente 3: Consciente del Contexto (Actor-Critic)
│   │   └── quality_evaluator_agent.py # Agente 4: Evaluador de Calidad & Coordinador
│   ├── train.py                      # Ciclo de entrenamiento multiagente (T1–T6)
│   └── evaluate.py                   # Evaluación integral, ablación (--ablation), robustez GAN y figuras
├── notebooks/
│   ├── colab_training.ipynb          # Notebook listo para entrenar en Google Colab (GPU T4)
│   └── demo_live.ipynb               # Notebook de demostración en vivo / video (consulta paso a paso)
├── tests/
│   └── test_multiagent_system.py     # Pruebas unitarias y de integración
├── checkpoints/                      # Checkpoints entrenados (`multiagent_best.pt`)
├── runs/                             # Historial de entrenamiento, métricas y figuras
├── data/                             # Cachés o splits locales
├── requirements.txt
└── README.md
```

---

## Configuración y Reproducción

### Ejecución Local
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Verificar pruebas unitarias
pytest tests/test_multiagent_system.py -v

# 2. Entrenar el ecosistema multiagente (reproducible con --seed 42)
python -m src.train --episodes 1200 --ae-epochs 12 --gan-epochs 15 --seed 42

# 3. Evaluar en el conjunto de prueba reservado y generar figuras
python -m src.evaluate --episodes 300

# 4. Ejecutar estudio de ablación (sin Router RL, sin cGAN T5, sin AE T4, sin RL T1)
python -m src.evaluate --ablation --train-episodes 1200 --episodes 300
```

### Ejecución en Google Colab (Recomendado para GPU T4)
Abre [notebooks/colab_training.ipynb](notebooks/colab_training.ipynb) en Google Colab, selecciona entorno con **GPU T4** y ejecuta todas las celdas. El notebook descarga automáticamente el dataset desde Kaggle (`kagglehub`), ejecuta las pruebas, entrena el sistema, genera las gráficas y respalda los artefactos en Google Drive.
