"""
================================================================================
 EXPORTAR CASOS DO CBIS-DDSM PARA PNG (já nomeados certo pra testar)
================================================================================
Escolhe algumas lesões do conjunto de teste (Calc-Test/Mass-Test) e exporta
as imagens DICOM correspondentes (recorte CC, recorte MLO, mamografia
completa — o que estiver disponível pra cada lesão) como PNG, já com o nome
no padrão que o analisar_casos_png.py espera:

    <caso_id>_recorte_cc.png
    <caso_id>_recorte_mlo.png
    <caso_id>_completa.png

O <caso_id> inclui o rótulo verdadeiro (BENIGN/MALIGNANT) só pra referência
sua — o script de diagnóstico não olha pra isso, é só pra facilitar conferir
se o modelo acertou.

Como rodar (a partir de ~/MARIA):
    source ~/tcia_env/bin/activate
    cd ~/MARIA
    python3 exportar_casos_teste_png.py --n 5

Isso exporta 5 lesões aleatórias do teste para ~/MARIA/casos_teste_png/.
Depois é só rodar:
    python3 analisar_casos_png.py --pasta ~/MARIA/casos_teste_png
================================================================================
"""

import argparse
import random
from pathlib import Path

from treinar_maria_cbis_ddsm import CFG, dicom_para_imagem_pil, escolher_arquivo_da_serie
from treinar_maria_multivista import parse_patient_id


def montar_grupos_lesao_com_rotulo(raiz_base: str, subsets, pastas_patologia):
    """Igual ao montar_grupos_lesao do avaliar_pipeline_final.py, mas guarda
    também o nome da pasta de patologia original (BENIGN/MALIGNANT) pra usar
    no nome do arquivo exportado."""
    raiz = Path(raiz_base)
    grupos = {}

    for subset in subsets:
        pasta_subset = raiz / subset
        if not pasta_subset.exists():
            continue

        for nome_pasta_pat in pastas_patologia:
            pasta_pat = pasta_subset / nome_pasta_pat
            if not pasta_pat.exists():
                continue
            for pasta_serie in pasta_pat.iterdir():
                if not pasta_serie.is_dir():
                    continue

                caminho_recorte, _c1, pid_recorte = escolher_arquivo_da_serie(pasta_serie, "recorte")

                if _c1 != "bateu_modo":  # fallback = mamografia inteira, não é recorte

                    caminho_recorte = None
                caminho_completa, _c2, pid_completa = escolher_arquivo_da_serie(pasta_serie, "completa")

                pid_raw = pid_recorte or pid_completa
                if pid_raw is None:
                    continue
                parsed = parse_patient_id(pid_raw)
                if parsed is None:
                    continue

                numero_paciente, lado, vista, numero_lesao = parsed
                chave_lesao = (numero_paciente, lado, numero_lesao)

                if chave_lesao not in grupos:
                    grupos[chave_lesao] = {
                        "rotulo_pasta": nome_pasta_pat,
                        "vistas": {},
                    }
                grupos[chave_lesao]["vistas"].setdefault(vista, {})
                if caminho_recorte:
                    grupos[chave_lesao]["vistas"][vista]["recorte"] = str(caminho_recorte)
                if caminho_completa:
                    grupos[chave_lesao]["vistas"][vista]["completa"] = str(caminho_completa)

    return grupos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5, help="Quantas lesões exportar.")
    parser.add_argument("--pasta_saida", default=str(Path.home() / "MARIA" / "casos_teste_png"))
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument(
        "--apenas_completas", action="store_true",
        help="Só exporta lesões que têm recorte CC + recorte MLO + completa (casos 'completos' para testar tudo de uma vez).",
    )
    args = parser.parse_args()

    print("📂 Agrupando lesões do conjunto de teste...")
    grupos = montar_grupos_lesao_com_rotulo(CFG.raiz_base, CFG.subsets_teste, CFG.pastas_patologia)
    print(f"   -> {len(grupos)} lesões encontradas no teste.")

    chaves = list(grupos.keys())
    if args.apenas_completas:
        chaves = [
            k for k in chaves
            if "CC" in grupos[k]["vistas"] and "MLO" in grupos[k]["vistas"]
            and "recorte" in grupos[k]["vistas"].get("CC", {})
            and "recorte" in grupos[k]["vistas"].get("MLO", {})
            and any("completa" in v for v in grupos[k]["vistas"].values())
        ]
        print(f"   -> {len(chaves)} lesões com recorte CC + MLO + completa disponíveis.")

    random.seed(args.semente)
    random.shuffle(chaves)
    chaves_escolhidas = chaves[: args.n]

    if not chaves_escolhidas:
        raise SystemExit("❌ Nenhuma lesão encontrada com os critérios pedidos.")

    pasta_saida = Path(args.pasta_saida).expanduser()
    pasta_saida.mkdir(parents=True, exist_ok=True)
    print(f"\n🖼️  Exportando {len(chaves_escolhidas)} lesão(ões) para: {pasta_saida}\n")

    for chave in chaves_escolhidas:
        numero_paciente, lado, numero_lesao = chave
        dados = grupos[chave]
        rotulo = dados["rotulo_pasta"]  # BENIGN, BENIGN_WITHOUT_CALLBACK ou MALIGNANT
        caso_id = f"P{numero_paciente}_{lado}_{numero_lesao}_{rotulo}"

        exportou_algo = False
        for vista, caminhos in dados["vistas"].items():
            sufixo_vista = {"CC": "recorte_cc", "MLO": "recorte_mlo"}.get(vista, "recorte")

            if "recorte" in caminhos:
                try:
                    imagem = dicom_para_imagem_pil(caminhos["recorte"])
                    imagem.save(pasta_saida / f"{caso_id}_{sufixo_vista}.png")
                    exportou_algo = True
                except Exception as e:
                    print(f"⚠️  Falha ao exportar recorte ({vista}) de {caso_id}: {e}")

            if "completa" in caminhos and not (pasta_saida / f"{caso_id}_completa.png").exists():
                try:
                    imagem = dicom_para_imagem_pil(caminhos["completa"])
                    imagem.save(pasta_saida / f"{caso_id}_completa.png")
                    exportou_algo = True
                except Exception as e:
                    print(f"⚠️  Falha ao exportar completa de {caso_id}: {e}")

        if exportou_algo:
            print(f"✔ {caso_id}")

    print(f"\n🎉 Concluído. Agora rode:\n   python3 analisar_casos_png.py --pasta {pasta_saida}")


if __name__ == "__main__":
    main()
