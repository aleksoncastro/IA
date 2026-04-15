import mlflow
import os
from pipeline import run_pipeline
from config_exp1 import config_exp1
from config_exp2 import config_exp2

def main():
    # 1. Setup
    if not os.path.exists("models"):
        os.makedirs("models")
        
    # Set tracking URI to local folder to avoid issues with special characters in user path
    mlflow.set_tracking_uri(f"file:///{os.path.join(os.getcwd(), 'mlruns').replace('\\', '/')}")
    mlflow.set_experiment("BEED-EEG-Epilepsy")
    
    experiments = [config_exp1, config_exp2]
    
    for config in experiments:
        print("\n" + "="*50)
        print(f"Iniciando Experimento: {config['run_name']}")
        print(f"Pergunta: {config['pergunta']}")
        print("="*50)
        
        try:
            run_pipeline(config)
        except Exception as e:
            print(f"Erro ao executar o experimento {config['run_name']}: {e}")

if __name__ == "__main__":
    main()
