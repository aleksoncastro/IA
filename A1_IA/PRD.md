# PRD: Pipeline de Treinamento com MLflow — BEED EEG Epilepsy

## Objetivo
Criar um pipeline de treinamento de modelo de ML com rastreamento de experimentos via MLflow, baseado no dataset BEED (UCI #1134) de sinais EEG para classificação de epilepsia.

## Contexto
Portabilidade de um notebook Jupyter para estrutura de pipeline organizada, com 2 experimentos distintos rastreados pelo MLflow.

## Estrutura de arquivos a criar
beed-mlflow/
├── pipeline.py          ← lógica principal de treino
├── config_exp1.py       ← configuração do experimento 1
├── config_exp2.py       ← configuração do experimento 2
├── run_experiments.py   ← script que executa os 2 experimentos
├── requirements.txt     ← dependências
└── README.md            ← documentação

## Dataset
- Nome: BEED (Bangalore EEG Epilepsy Dataset)
- UCI ID: 1134
- Download via URL: https://archive.ics.uci.edu/static/public/1134/beed:+bangalore+eeg+epilepsy+dataset.zip
- 8.000 amostras, 16 features (canais EEG), 4 classes (coluna 'y')
- Classes: 0=Saudável, 1=Crise generalizada, 2=Crise focal, 3=Evento de crise

## Modelo: EEG_MLP (PyTorch)
Arquitetura: 16 → 64 → 128 → 64 → 32 → 4
- BatchNorm1d após cada camada densa (exceto última)
- ReLU como ativação
- Dropout configurável por parâmetro
- Saída: logits para 4 classes

## pipeline.py — função run_pipeline(config: dict)
Deve executar as seguintes etapas dentro de mlflow.start_run():

1. mlflow.log_params(config)
2. Download e leitura do CSV do zip
3. Split estratificado: 70% treino / 15% validação / 15% teste
4. Normalização Z-score (StandardScaler fit apenas no treino)
5. Conversão para tensores PyTorch + DataLoader (batch_size do config)
6. Instanciar EEG_MLP com dropout do config
7. Otimizador: Adam com lr e weight_decay do config
8. Scheduler: ReduceLROnPlateau(factor=0.5, patience=5)
9. Loop de treino com Early Stopping (patience do config):
   - A cada época: mlflow.log_metric("train_loss", ..., step=epoch)
   - A cada época: mlflow.log_metric("val_loss", ..., step=epoch)
   - A cada época: mlflow.log_metric("val_acc", ..., step=epoch)
   - Salvar melhor modelo em models/best_model_{run_name}.pth
10. Avaliação no conjunto de teste:
    - mlflow.log_metric("test_accuracy", ...)
    - mlflow.log_metric("f1_macro", ...)
    - mlflow.log_metric("f1_weighted", ...)
11. mlflow.pytorch.log_model(model, "model")

## config_exp1.py
config_exp1 = {
    "run_name": "exp1_lr_baixo",
    "pergunta": "Taxa de aprendizado menor melhora a generalização?",
    "lr": 0.0001,
    "dropout": 0.3,
    "batch_size": 64,
    "epochs": 100,
    "patience": 10,
    "weight_decay": 1e-4,
    "seed": 42,
}

## config_exp2.py
config_exp2 = {
    "run_name": "exp2_dropout_alto",
    "pergunta": "Dropout maior reduz overfitting no EEG?",
    "lr": 0.001,
    "dropout": 0.5,
    "batch_size": 32,
    "epochs": 100,
    "patience": 10,
    "weight_decay": 1e-3,
    "seed": 42,
}

## run_experiments.py
- Importar run_pipeline, config_exp1, config_exp2
- Criar pasta models/ se não existir
- Chamar mlflow.set_experiment("BEED-EEG-Epilepsy") antes dos runs
- Rodar os 2 experimentos em sequência
- Printar a pergunta de cada experimento antes de rodar

## requirements.txt
mlflow
torch
scikit-learn
numpy
pandas
requests
seaborn
matplotlib

## README.md
Incluir:
- Descrição do projeto
- Tabela com os 2 experimentos e suas perguntas
- Instruções: pip install -r requirements.txt → python run_experiments.py → mlflow ui
- Como interpretar os resultados no dashboard

## .gitignore
mlruns/
__pycache__/
*.pth
models/

## Restrições
- Python 3.8+
- Não usar ucimlrepo (não suporta este dataset ainda)
- O download do dataset deve ser feito via requests + zipfile
- O MLflow deve ser configurado para salvar localmente (sem servidor remoto)
- Seed fixo (42) para reprodutibilidade