import os
import sys
import subprocess
# Estas duas linhas abaixo vão forçar a instalaçaão pelo próprio script:
subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas", "tcia-utils"])
import re
import random
import pandas as pd 
from pathlib import Path
from tcia_utils import nbia

def extrair_uid(caminho):
    """
    Extrai o SeriesInstanceUID do padrão de texto da coluna image_file_path.
    Geralmente, o CBIS-DDSM possui o UID da série na estrutura de pastas.
    """
    if pd.isna(caminho):
        return None
    # Busca por padrões numéricos longos separados por pontos (padrão DICOM UID)
    matches = re.findall(r'1\.3\.6\.1\.4\.1\.9363\.[0-9\.]+', str(caminho))
    # No CBIS-DDSM, o segundo UID no caminho costuma ser o SeriesInstanceUID
    return matches[1] if len(matches) > 1 else (matches[0] if matches else None)

def main():
    collection = "CBIS-DDSM"
    
    # 1. Configuração dos caminhos (Alterado para a pasta csv_meta)
    csv_dir = Path(r"C:\Users\nucle\OneDrive\Desktop\MARIA 2026\csv_meta")
    output_dir = "./cbis_ddsm_raw"
    
    patterns = [
        "calc_case_description_train_set.csv",
        "calc_case_description_test_set.csv",
        "mass_case_description_train_set.csv",
        "mass_case_description_test_set.csv"
    ]

    print("Carregando arquivos CSV de metadados...")
    dfs = []
    for fname in patterns:
        fpath = csv_dir / fname
        if fpath.exists():
            dfs.append(pd.read_csv(fpath))
        else:
            print(f"Aviso: {fname} não encontrado em {csv_dir}")

    if not dfs:
        raise FileNotFoundError(
            f"Nenhum arquivo CSV do CBIS-DDSM foi encontrado em: '{csv_dir.absolute()}'. "
            "Certifique-se de colocar os 4 arquivos CSV dentro da pasta 'csv_meta' antes de rodar."
        )

    # Concatenar e padronizar colunas
    df = pd.concat(dfs, ignore_index=True)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # 2. Amostragem Aleatória de 10% dos Pacientes (Garante consistência do split)
    unique_patients = df["patient_id"].dropna().unique().tolist()
    total_patients = len(unique_patients)
    sample_size = int(total_patients * 0.10)
    
    random.seed(42)  # Mantém o mesmo sorteio se precisar rodar de novo
    sampled_patients = random.sample(unique_patients, sample_size)
    
    df_sample = df[df["patient_id"].isin(sampled_patients)].copy()
    print(f"Total de pacientes no banco: {total_patients}")
    print(f"Pacientes selecionados para a amostra (10%): {len(sampled_patients)}")

    # 3. Extração dos UIDs das séries para o download
    print("Mapeando caminhos de arquivos para IDs do TCIA...")
    df_sample["series_uid"] = df_sample["image_file_path"].apply(extrair_uid)
    series_uids = df_sample["series_uid"].dropna().unique().tolist()

    if not series_uids:
        print("Erro: Não foi possível extrair nenhum SeriesInstanceUID válido da coluna image_file_path.")
        return

    print(f"Total de séries (exames/visões) a baixar: {len(series_uids)}")

    # 4. Executar o download direcionado via API do TCIA
    print(f"Iniciando download na pasta: {output_dir}...")
    try:
        nbia.downloadSeries(series_uids, input_type="list", path=output_dir)
        print("\n[SUCESSO] Download dos 10% concluído com sucesso!")
        print(f"Os arquivos brutos estão prontos em: {os.path.abspath(output_dir)}")
    except Exception as e:
        print(f"\n[ERRO] Ocorreu uma falha durante o download: {e}")

if __name__ == "__main__":
    main()