import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from ollama import Client

RAIZ = Path(__file__).resolve().parents[2]  # raiz do repositório
sys.path.insert(0, str(RAIZ))  # pacote estegano
sys.path.insert(0, str(RAIZ / "experimentos" / "benchmark"))  # benchmark_modelos

from estegano import OllamaChat
from benchmark_modelos import (MENSAGENS, MODELO_JUIZ, TIMEOUT_JUIZ, anexar_jsonl, descarregar, formatar_duracao, formatar_planilhas, julgar_texto, ler_jsonl, limpar, ultimos_por_id)
from estegano import ESTRATEGIAS, EsteganografiaComSenha, decodificar, posicoes_da_senha

PASTA = os.path.join("experimento_chave", "saidas")
ARQUIVO_SELECAO = os.path.join("saidas_benchmark", "selecao_modelos.json")

ESTRATEGIAS_TESTE = {"P0": "Atual (LLM escolhe a posição + token)", **ESTRATEGIAS}
GENEROS = [("Narrativo", "Conto"), ("Dissertativo", "Artigo de opinião")] # Os mesmos da eliminatória
REPETICOES = 1
MAX_TENTATIVAS = 5
TIMEOUT_SEGUNDOS = 60


def senha_da_mensagem(msg):
    # Senha fixa por mensagem: todos os modelos e estratégias recebem as mesmas posições-alvo
    return f"senha-tcc-{msg['id']}"


class Experimento:
    def __init__(self, pasta, modelos, generos, mensagens, repeticoes):
        self.pasta = pasta
        self.modelos = modelos # [(modelo, think)]
        self.generos = generos
        self.mensagens = mensagens
        self.repeticoes = repeticoes
        self.client = Client()
        os.makedirs(pasta, exist_ok=True)
        self.arq_execucoes = os.path.join(pasta, "execucoes.jsonl")
        self.arq_julgamentos = os.path.join(pasta, "julgamentos.jsonl")

    def executar(self, modelo, think, estrategia, tipo, genero, msg, rep):
        senha = senha_da_mensagem(msg)
        originais = msg["mensagem"].split()
        registro = {
            "id": f"{modelo}|{estrategia}|{genero}|{msg['id']}|{rep}",
            "data": datetime.now().isoformat(timespec="seconds"),
            "modelo": modelo, "estrategia": estrategia, "estrategia_nome": ESTRATEGIAS_TESTE[estrategia],
            "tipo": tipo, "genero": genero, "mensagem_id": msg["id"], "mensagem": msg["mensagem"],
            "tema": msg["tema"], "repeticao": rep, "n_palavras": len(originais), "erro": None,
        }
        inicio = time.time()
        try:
            if estrategia == "P0":
                chat = OllamaChat(modelo, max_retries=MAX_TENTATIVAS, timeout_seconds=TIMEOUT_SEGUNDOS, think=think, verbose=False)
                chat.model_client = Client(timeout=TIMEOUT_SEGUNDOS)
                texto, token = chat.encode_message(msg["mensagem"], msg["tema"], tipo, genero)
                decodificada = chat.decode_message(texto, token)
                stats = [{**s, "posicao_alvo": None, "posicao_obtida": None} for s in chat.estatisticas]
                senha_errada = None
            else:
                est = EsteganografiaComSenha(modelo, estrategia, MAX_TENTATIVAS, TIMEOUT_SEGUNDOS, think)
                texto = est.codificar(msg["mensagem"], senha, msg["tema"], tipo, genero)
                decodificada = decodificar(texto, senha)
                senha_errada = decodificar(texto, senha + "-errada")
                stats = est.estatisticas
                token = None
        except Exception as e:
            registro.update(erro=f"{type(e).__name__}: {e}", tempo_total_s=round(time.time() - inicio, 2))
            return registro

        n = len(originais)
        palavras_decod = decodificada.split()
        acertos = sum(1 for o, d in zip(originais, palavras_decod) if limpar(o) == limpar(d))
        com_alvo = [s for s in stats if s["posicao_alvo"] is not None]
        registro.update({
            "taxa_sucesso_palavra": sum(s["sucesso"] for s in stats) / n,
            "decodificacao_correta": acertos == n and len(palavras_decod) == n,
            "taxa_palavras_decodificadas": acertos / n,
            "mensagem_decodificada": decodificada,
            "decodificada_senha_errada": senha_errada,
            "media_tentativas_palavra": sum(s["tentativas"] for s in stats) / n,
            "timeouts": sum(s["timeouts"] for s in stats),
            "erro_medio_posicao": (sum(abs(s["posicao_obtida"] - s["posicao_alvo"]) for s in com_alvo if s["posicao_obtida"] > 0) / max(1, sum(s["posicao_obtida"] > 0 for s in com_alvo)) if com_alvo else None),
            "tempo_total_s": round(time.time() - inicio, 2),
            "tempo_medio_palavra_s": round(sum(s["tempo_s"] for s in stats) / n, 2),
            "media_palavras_paragrafo": round(sum(s["palavras_paragrafo"] for s in stats) / n, 1),
            "texto": texto, "token": token, "estatisticas": stats,
        })
        return registro

    def gerar(self):
        print(f"\n{'='*60}\nGERAR\n{'='*60}")
        feitos = {r["id"] for r in ler_jsonl(self.arq_execucoes) if not r["erro"]} # Erros são refeitos
        tarefas = [(m, think, e, t, g, msg, rep) for m, think in self.modelos for e in ESTRATEGIAS_TESTE for t, g in self.generos for msg in self.mensagens for rep in range(1, self.repeticoes + 1) if f"{m}|{e}|{g}|{msg['id']}|{rep}" not in feitos]
        print(f"{len(feitos)} execuções já feitas, {len(tarefas)} pendentes.")
        inicio, carregado = time.time(), None
        for k, (m, think, e, t, g, msg, rep) in enumerate(tarefas, 1):
            if m != carregado:
                if carregado:
                    descarregar(self.client, carregado)
                print(f"\n>>> Carregando {m}...")
                self.client.generate(model=m, prompt='')
                carregado = m
            restante = (time.time() - inicio) / (k - 1) * (len(tarefas) - k + 1) if k > 1 else 0
            print(f"[{k}/{len(tarefas)}] {m} | {e} | {g} | {msg['id']} | restante ~{formatar_duracao(restante)}")
            r = self.executar(m, think, e, t, g, msg, rep)
            anexar_jsonl(self.arq_execucoes, r)
            if r["erro"]:
                print(f"    ERRO: {r['erro']}")
            else:
                alvos = [s["posicao_alvo"] for s in r["estatisticas"]]
                obtidas = [s["posicao_obtida"] for s in r["estatisticas"]]
                print(f"    '{r['mensagem_decodificada']}' | correta: {r['decodificacao_correta']} | " f"alvo {alvos} obtida {obtidas} | {r['tempo_total_s']}s")
        if carregado:
            descarregar(self.client, carregado)

    def julgar(self):
        print(f"\n{'='*60}\nJULGAR ({MODELO_JUIZ})\n{'='*60}")
        julgados = {j["id"] for j in ler_jsonl(self.arq_julgamentos)}
        pendentes = [r for r in ler_jsonl(self.arq_execucoes) if r["id"] not in julgados and not r["erro"] and (r.get("texto") or "").strip()]
        print(f"{len(julgados)} já julgadas, {len(pendentes)} pendentes.")
        if not pendentes:
            return
        juiz = Client(timeout=TIMEOUT_JUIZ)
        self.client.generate(model=MODELO_JUIZ, prompt='')
        for k, r in enumerate(pendentes, 1):
            print(f"[{k}/{len(pendentes)}] {r['id']}")
            anexar_jsonl(self.arq_julgamentos, julgar_texto(juiz, r))
        descarregar(self.client, MODELO_JUIZ)

    def relatorio(self):
        print(f"\n{'='*60}\nRELATÓRIO\n{'='*60}")
        execucoes = ultimos_por_id(ler_jsonl(self.arq_execucoes))
        if not execucoes:
            print("Nenhuma execução encontrada.")
            return
        df = pd.DataFrame(execucoes)
        notas = ["naturalidade", "aderencia_genero", "coerencia"]
        julg = pd.DataFrame(ler_jsonl(self.arq_julgamentos))
        if not julg.empty:
            julg = julg.drop_duplicates("id", keep="last")[["id"] + notas + ["justificativa"]] \
                .rename(columns={"justificativa": "justificativa_juiz"})
            df = df.merge(julg, on="id", how="left")
        for n in notas + ["justificativa_juiz"]:
            if n not in df:
                df[n] = None
        for n in notas:
            df[n] = df[n].astype(float)
        df["nota_media"] = df[notas].mean(axis=1)
        df["decodificacao_correta"] = df["decodificacao_correta"].astype(float)

        metricas = {
            "execucoes": ("id", "count"),
            "erros": ("erro", lambda s: s.notna().sum()),
            "taxa_decodificacao_correta": ("decodificacao_correta", "mean"),
            "taxa_palavras_decodificadas": ("taxa_palavras_decodificadas", "mean"),
            "taxa_sucesso_palavra": ("taxa_sucesso_palavra", "mean"),
            "media_tentativas_palavra": ("media_tentativas_palavra", "mean"),
            "erro_medio_posicao": ("erro_medio_posicao", "mean"),
            "timeouts_por_execucao": ("timeouts", "mean"),
            "tempo_medio_palavra_s": ("tempo_medio_palavra_s", "mean"),
            "naturalidade": ("naturalidade", "mean"),
            "aderencia_genero": ("aderencia_genero", "mean"),
            "coerencia": ("coerencia", "mean"),
            "nota_media": ("nota_media", "mean"),
        }
        resumo_estrategia = df.groupby(["estrategia", "estrategia_nome"]).agg(**metricas).reset_index()
        resumo_modelo = df.groupby(["estrategia", "modelo"]).agg(**metricas).reset_index()

        palavras = pd.DataFrame([{"id": r["id"], "modelo": r["modelo"], "estrategia": r["estrategia"],
                                  "genero": r["genero"], "mensagem_id": r["mensagem_id"], **s} for r in execucoes for s in r.get("estatisticas") or []])

        colunas = ["id", "estrategia", "estrategia_nome", "modelo", "tipo", "genero", "mensagem_id", "mensagem",
"tema", "decodificacao_correta", "taxa_palavras_decodificadas", "mensagem_decodificada",
"decodificada_senha_errada", "taxa_sucesso_palavra", "media_tentativas_palavra",
"erro_medio_posicao", "timeouts", "tempo_total_s", "tempo_medio_palavra_s",
"media_palavras_paragrafo", "naturalidade", "aderencia_genero", "coerencia", "nota_media",
"justificativa_juiz", "erro", "data", "texto", "token"]

        arquivo = os.path.join(self.pasta, f"relatorio_chave_{datetime.now():%Y-%m-%d_%H%M}.xlsx")
        with pd.ExcelWriter(arquivo, engine="openpyxl") as writer:
            pd.DataFrame([{"estrategia": k, "descricao": v} for k, v in ESTRATEGIAS_TESTE.items()]) \
                .to_excel(writer, sheet_name="Estrategias", index=False)
            resumo_estrategia.to_excel(writer, sheet_name="Resumo_Estrategia", index=False)
            resumo_modelo.to_excel(writer, sheet_name="Resumo_Modelo", index=False)
            df[[c for c in colunas if c in df]].to_excel(writer, sheet_name="Execucoes", index=False)
            palavras.to_excel(writer, sheet_name="Palavras", index=False)
            linha = 0
            for titulo, valor in [("% de palavras decodificadas corretamente", "taxa_palavras_decodificadas"), ("Tempo médio por palavra (s)", "tempo_medio_palavra_s"), ("Nota média do juiz (1-5)", "nota_media")]:
                pivo = df.pivot_table(index="modelo", columns="estrategia", values=valor, aggfunc="mean")
                pd.DataFrame([[titulo]]).to_excel(writer, sheet_name="Modelo_x_Estrategia", startrow=linha, index=False, header=False)
                pivo.to_excel(writer, sheet_name="Modelo_x_Estrategia", startrow=linha + 1)
                linha += len(pivo) + 4
            formatar_planilhas(writer.book)
        print(f"Relatório salvo em: {arquivo}")


def main():
    parser = argparse.ArgumentParser(description="Experimento de esteganografia com senha.")
    parser.add_argument("fase", nargs="?", choices=["gerar", "julgar", "relatorio"])
    parser.add_argument("--rapido", action="store_true", help="1 modelo, 1 gênero, 1 mensagem.")
    args = parser.parse_args()

    with open(ARQUIVO_SELECAO, "r", encoding="utf-8") as f:
        modelos = [(s["modelo"], False if s["raciocinio"] else None) for s in json.load(f) if s["selecionado"]]

    if args.rapido:
        exp = Experimento(os.path.join(PASTA, "rapido"), [m for m in modelos if m[0] == "gemma3:4b"], GENEROS[:1], [m for m in MENSAGENS if m["id"] == "M3"], 1)
    else:
        exp = Experimento(PASTA, modelos, GENEROS, MENSAGENS, REPETICOES)

    for fase in ([args.fase] if args.fase else ["gerar", "julgar", "relatorio"]):
        getattr(exp, fase)()


if __name__ == "__main__":
    main()
