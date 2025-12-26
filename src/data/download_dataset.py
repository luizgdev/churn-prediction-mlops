import kagglehub
import shutil
import logging
import sys
from pathlib import Path
from typing import Optional

# Configuração de Logging Profissional
# Isso permite ver timestamps e níveis de erro (INFO, ERROR, WARNING)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout) # Garante que saia no terminal/logs do CI
    ]
)

logger = logging.getLogger(__name__)

# Constantes (Fácil de alterar se mudar o projeto)
DATASET_HANDLE = "blastchar/telco-customer-churn"
RAW_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw"
DESTINATION_FILENAME = "telco_customer_churn.csv"

def download_data(
    dataset_handle: str = DATASET_HANDLE, 
    output_dir: Path = RAW_DATA_PATH
) -> None:
    """
    Baixa o dataset do Kaggle e move o arquivo CSV para a pasta raw.
    
    Args:
        dataset_handle (str): O identificador do dataset no Kaggle.
        output_dir (Path): O caminho onde o arquivo deve ser salvo.
    """
    
    logger.info(f"Iniciando processo de download para: {dataset_handle}")

    # 1. Garantir que o diretório de destino existe
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.error(f"Falha ao criar diretório {output_dir}: {e}")
        raise

    # 2. Tentar baixar o dataset (Network Operation)
    try:
        logger.info("Conectando ao KaggleHub...")
        path_cache = kagglehub.dataset_download(dataset_handle)
        logger.info(f"Download concluído com sucesso no cache: {path_cache}")
    except Exception as e:
        # Captura erros de autenticação, internet ou API fora do ar
        logger.error(f"Erro crítico ao baixar dataset. Verifique sua conexão e credenciais (kaggle.json). Detalhe: {e}")
        raise 

    # 3. Processar e Mover o arquivo (File System Operation)
    try:
        cache_dir = Path(path_cache)
        # Busca qualquer arquivo .csv na pasta baixada
        csv_files = list(cache_dir.glob("*.csv"))

        if not csv_files:
            error_msg = "Nenhum arquivo .csv encontrado no pacote baixado."
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        source_file = csv_files[0]
        dest_file = output_dir / DESTINATION_FILENAME

        logger.info(f"Arquivo CSV identificado: {source_file.name}")
        
        # Usamos copy2 para preservar metadados (data de criação/modificação)
        shutil.copy2(source_file, dest_file)
        
        logger.info(f"Sucesso! Dataset salvo em: {dest_file}")

    except PermissionError:
        logger.error(f"Erro de permissão ao escrever em {dest_file}. Verifique as permissões da pasta.")
        raise
    except Exception as e:
        logger.error(f"Erro inesperado ao mover o arquivo: {e}")
        raise

if __name__ == "__main__":
    try:
        download_data()
    except Exception:
        # Garante que o script retorne código de erro para o sistema (útil para CI/CD parar se falhar)
        sys.exit(1)
