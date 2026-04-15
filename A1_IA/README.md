# BEED EEG Epilepsy - MLflow Training Pipeline

## Descrição do Projeto
Este projeto implementa um pipeline de treinamento de Deep Learning para a classificação de sinais de EEG (Eletroencefalografia) utilizando o dataset **BEED (Bangalore EEG Epilepsy Dataset)**. O objetivo é classificar os sinais em quatro categorias: Saudável, Crise Generalizada, Crise Focal e Evento de Crise.

O pipeline utiliza **PyTorch** para a construção da rede neural (MLP) e **MLflow** para o rastreamento de experimentos, métricas e versionamento de modelos.

## Experimentos

| Experimento | Run Name | Pergunta de Pesquisa |
| :--- | :--- | :--- |
| **1** | exp1_lr_baixo | Taxa de aprendizado menor melhora a generalização? |
| **2** | exp2_dropout_alto | Dropout maior reduz overfitting no EEG? |

## Como Executar

### 1. Instalar dependências
Certifique-se de ter o Python 3.8+ instalado.
```bash
pip install -r requirements.txt
```

### 2. Rodar o pipeline
O script `run_experiments.py` executará automaticamente os dois experimentos configurados.
```bash
python run_experiments.py
```

### 3. Visualizar no MLflow
Após a execução, você pode abrir o painel do MLflow para comparar os resultados:
```bash
mlflow ui
```
Acesse `http://localhost:5000` no seu navegador.

## Estrutura do Projeto
- `pipeline.py`: Lógica de pré-processamento, modelo, treino e avaliação.
- `config_exp1.py` & `config_exp2.py`: Arquivos de hiperparâmetros.
- `run_experiments.py`: Orquestrador dos runs.
- `models/`: Pasta (gerada automaticamente) que armazena os pesos dos melhores modelos (`.pth`).

## Interpretação dos Resultados
No dashboard do MLflow, você pode:
- Comparar **Accuracy** e **F1-Score** entre os runs.
- Verificar as curvas de **Loss** (treino vs validação) para identificar overfitting.
- Visualizar os parâmetros utilizados em cada experimento.
