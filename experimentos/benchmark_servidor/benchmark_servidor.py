"""
Benchmark no servidor de LLM: os mesmos testes do benchmark_modelos.py (10 gêneros, mensagens M1 a M3, 3 repetições,
mesmas senhas e mesmo juiz), agora com o P0 a P4 e com os 4 modelos que estão no servidor.

Fases (sem fase, roda todas em sequência):
    verificar   confere se o servidor responde e tem os modelos e o juiz
    gerar       gera os textos           -> saidas_benchmark_servidor/execucoes.jsonl
    julgar      notas do juiz            -> saidas_benchmark_servidor/julgamentos.jsonl
    relatorio   planilha Excel           -> saidas_benchmark_servidor/relatorio_servidor_<data>.xlsx

Cada execução é gravada assim que termina. Se o script parar (Ctrl+C, queda de rede, computador desligado), basta
rodar o mesmo comando de novo: ele pula o que já foi feito e refaz as execuções que deram erro.

Rode da raiz do repositório:
    python experimentos/benchmark_servidor/benchmark_servidor.py --rapido     # teste curto, em uma pasta separada
    python experimentos/benchmark_servidor/benchmark_servidor.py              # benchmark completo
O programa pergunta a URL do servidor de LLM. Ela também pode vir no argumento --llm servidor <URL>.
"""
import argparse
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd
from ollama import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raiz do repositório (pacote estegano)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from estegano import (AJUDA_LLM, EsteganografiaComSenha, OllamaChat, TIPOS_TEXTUAIS, decodificar,  # noqa: E402
                      descricao_llm, ler_llm, posicao_maxima)
from estegano.p4_frase_ancora import estrategia as p4  # noqa: E402
from benchmark_modelos import (MAX_RETRIES, MENSAGENS, MODELO_JUIZ, REPETICOES, TIMEOUT_JUIZ,  # noqa: E402
                               TIMEOUT_SEGUNDOS, erro_medio_posicao, formatar_duracao, formatar_planilhas,
                               id_execucao, julgar_texto, limpar, sem_conexao, senha_da_mensagem)

MODELOS = [
    {"modelo": "gemma2:9b", "familia": "Gemma"},
    {"modelo": "gemma3:4b", "familia": "Gemma"},
    {"modelo": "ministral-3:8b", "familia": "Mistral"},
    {"modelo": "granite4.1:8b", "familia": "Granite"},
]
ESTRATEGIAS = {
    "P0": "Atual (LLM escolhe a posição + token)",
    "P1": "Senha (pedido direto da posição à LLM)",
    "P2": "Senha (lista numerada)",
    "P3": "Senha (posição pelo código + continuação)",
    "P4": "Senha (frase-âncora: a LLM escreve a frase e o código escolhe)",
}
PASTA = "saidas_benchmark_servidor"
PASTA_BENCHMARK_LOCAL = "saidas_benchmark"  # benchmark antigo, para a aba de comparação
AVISO_SEM_SERVIDOR = ("\n[PARADO] O servidor de LLM não respondeu (rede ou servidor fora do ar). "
                      "Confira a conexão e rode o mesmo comando para continuar.")

trava = threading.Lock()


def ler_jsonl(caminho):
    """Lê o arquivo ignorando uma última linha cortada (o script pode ter parado no meio da escrita)."""
    if not os.path.exists(caminho):
        return []
    registros = []
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            try:
                registros.append(json.loads(linha))
            except json.JSONDecodeError:
                pass
    return registros


def anexar_jsonl(caminho, registro):
    with trava, open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def ultimos_por_id(registros):
    return list({r["id"]: r for r in registros}.values())


class BenchmarkServidor:
    def __init__(self, host, pasta, modelos, generos, mensagens, repeticoes, estrategias, simultaneos):
        self.host = host
        self.pasta = pasta
        self.modelos = modelos
        self.generos = generos
        self.mensagens = mensagens
        self.repeticoes = repeticoes
        self.estrategias = estrategias
        self.simultaneos = simultaneos
        self.client = Client(host=host, timeout=120)
        os.makedirs(pasta, exist_ok=True)
        self.arq_execucoes = os.path.join(pasta, "execucoes.jsonl")
        self.arq_julgamentos = os.path.join(pasta, "julgamentos.jsonl")

    def think(self, modelo):
        """Desliga o raciocínio nos modelos que o têm, como no benchmark antigo."""
        try:
            return False if "thinking" in list(self.client.show(modelo).capabilities or []) else None
        except Exception:
            return None

    def verificar(self):
        print(f"LLM: {descricao_llm(self.host)}")
        try:
            versao = httpx.get(f"{self.host}/api/version", timeout=15).json().get("version")
            disponiveis = {m.model for m in self.client.list().models}
        except Exception as e:
            sys.exit(f"O servidor não respondeu: {e}")
        print(f"Ollama {versao}")
        faltando = [m for m in [c["modelo"] for c in self.modelos] + [MODELO_JUIZ] if m not in disponiveis]
        for m in [c["modelo"] for c in self.modelos] + [MODELO_JUIZ]:
            print(f"  [{'ok' if m in disponiveis else 'FALTA'}] {m}")
        if faltando:
            sys.exit(f"Modelos que faltam no servidor: {', '.join(faltando)}")

    def executar(self, modelo, familia, think, estrategia, tipo, genero, msg, repeticao):
        palavras = msg["mensagem"].split()
        n = len(palavras)
        registro = {
            "id": id_execucao(modelo, "A", estrategia, genero, msg["id"], repeticao),
            "fase": "benchmark_servidor", "origem": "servidor", "llm_host": self.host,
            "estrategia": estrategia, "data": datetime.now().isoformat(timespec="seconds"),
            "modelo": modelo, "familia": familia, "grupo": "A",
            "raciocinio": {None: "sem suporte", False: "desligado"}[think],
            "tipo": tipo, "genero": genero, "mensagem_id": msg["id"], "mensagem": msg["mensagem"],
            "tema": msg["tema"], "repeticao": repeticao, "n_palavras": n, "timeout_s": TIMEOUT_SEGUNDOS,
            "max_retries": MAX_RETRIES, "posicao_maxima": None if estrategia == "P0" else posicao_maxima(estrategia),
            "pedidos_simultaneos": self.simultaneos, "erro": None,
        }
        inicio = time.time()
        modos_antes = len(p4.MODOS)
        try:
            if estrategia == "P0":
                # P0: a LLM escolhe a posição, e as posições vão num token
                chat = OllamaChat(modelo, max_retries=MAX_RETRIES, timeout_seconds=TIMEOUT_SEGUNDOS, think=think,
                                  verbose=False)
                chat.model_client = Client(host=self.host, timeout=TIMEOUT_SEGUNDOS)
                texto, token = chat.encode_message(msg["mensagem"], msg["tema"], tipo, genero)
                decodificada = chat.decode_message(texto, token)
                stats = chat.estatisticas
            else:
                senha, token = senha_da_mensagem(msg), None
                est = EsteganografiaComSenha(modelo, estrategia, MAX_RETRIES, TIMEOUT_SEGUNDOS, think, host=self.host)
                texto = est.codificar(msg["mensagem"], senha, msg["tema"], tipo, genero)
                decodificada = decodificar(texto, senha, posicao_maxima(estrategia))
                stats = est.estatisticas
        except Exception as e:
            registro["erro"] = f"{type(e).__name__}: {e}"
            registro["tempo_total_s"] = round(time.time() - inicio, 2)
            return registro

        palavras_decod = decodificada.split()
        acertos = sum(1 for o, d in zip(palavras, palavras_decod) if limpar(o) == limpar(d))
        paragrafos = [p for p in texto.split("\n\n") if p.strip()]
        registro.update({
            "palavras_inseridas": sum(s["sucesso"] for s in stats),
            "taxa_insercao": sum(s["sucesso"] for s in stats) / n,
            "decodificacao_correta": acertos == n and len(palavras_decod) == n,
            "taxa_palavras_decodificadas": acertos / n,
            "mensagem_decodificada": decodificada,
            "total_tentativas": sum(s["tentativas"] for s in stats),
            "media_tentativas_palavra": sum(s["tentativas"] for s in stats) / n,
            "timeouts": sum(s["timeouts"] for s in stats),
            "palavras_repetidas": sum(1 for s in stats if s["ocorrencias"] > 1),
            "n_paragrafos": len(paragrafos),
            "paragrafos_desalinhados": len(paragrafos) != n,
            "tempo_total_s": round(time.time() - inicio, 2),
            "tempo_medio_palavra_s": round(sum(s["tempo_s"] for s in stats) / n, 2),
            "media_palavras_paragrafo": round(sum(s["palavras_paragrafo"] for s in stats) / n, 1),
            "erro_medio_posicao": erro_medio_posicao(stats),
            "texto": texto,
            "token": token,
            "estatisticas": stats,
        })
        # MODOS é global: só dá para atribuir os caminhos a esta execução quando elas rodam uma de cada vez
        if estrategia == "P4" and self.simultaneos == 1:
            registro["p4_caminhos"] = dict(Counter(p4.MODOS[modos_antes:]))
        return registro

    def gerar(self):
        feitos = {r["id"] for r in ultimos_por_id(ler_jsonl(self.arq_execucoes)) if not r.get("erro")}
        tarefas = []
        for c in self.modelos:
            think = self.think(c["modelo"])
            for estrategia in self.estrategias:
                for tipo, genero in self.generos:
                    for msg in self.mensagens:
                        for rep in range(1, self.repeticoes + 1):
                            if id_execucao(c["modelo"], "A", estrategia, genero, msg["id"], rep) not in feitos:
                                tarefas.append((c["modelo"], c["familia"], think, estrategia, tipo, genero, msg, rep))
        total = len(tarefas)
        print(f"\nGERAR: {len(feitos)} execuções já feitas, {total} pendentes ({self.simultaneos} por vez).")
        if not total:
            return

        inicio = time.time()
        feitas = 0
        parar = threading.Event()

        def rodar(tarefa):
            nonlocal feitas
            if parar.is_set():
                return
            modelo, _, _, estrategia, _, genero, msg, rep = tarefa
            registro = self.executar(*tarefa)
            if sem_conexao(registro["erro"]):
                # Sem gravar: senão marcamos como erro todas as execuções que faltam
                parar.set()
                return
            anexar_jsonl(self.arq_execucoes, registro)
            with trava:
                feitas += 1
                decorrido = time.time() - inicio
                restante = decorrido / feitas * (total - feitas)
                situacao = (f"ERRO: {registro['erro']}" if registro["erro"] else
                            f"'{registro['mensagem_decodificada']}' ({'certa' if registro['decodificacao_correta'] else 'errada'}, "
                            f"{registro['tempo_total_s']:.0f} s)")
                print(f"[{feitas}/{total}] {modelo} | {estrategia} | {genero} | {msg['id']} | rep {rep} | {situacao} | "
                      f"restante ~{formatar_duracao(restante)}", flush=True)

        if self.simultaneos == 1:
            for tarefa in tarefas:
                rodar(tarefa)
        else:
            with ThreadPoolExecutor(max_workers=self.simultaneos) as executor:
                list(executor.map(rodar, tarefas))
        if parar.is_set():
            print(AVISO_SEM_SERVIDOR)

    def julgar(self):
        julgados = {j["id"] for j in ultimos_por_id(ler_jsonl(self.arq_julgamentos)) if not j.get("erro")}
        pendentes = [r for r in ultimos_por_id(ler_jsonl(self.arq_execucoes))
                     if r["id"] not in julgados and not r.get("erro") and r.get("texto", "").strip()]
        print(f"\nJULGAR ({MODELO_JUIZ}): {len(julgados)} já julgadas, {len(pendentes)} pendentes.")
        juiz = Client(host=self.host, timeout=TIMEOUT_JUIZ)
        inicio = time.time()
        for k, r in enumerate(pendentes, 1):
            julgamento = julgar_texto(juiz, r)
            if sem_conexao(julgamento["erro"]):
                print(AVISO_SEM_SERVIDOR)
                return
            anexar_jsonl(self.arq_julgamentos, julgamento)
            restante = (time.time() - inicio) / k * (len(pendentes) - k)
            nota = julgamento.get("erro") or f"notas {julgamento.get('naturalidade')}/{julgamento.get('aderencia_genero')}/" \
                                             f"{julgamento.get('coerencia')}"
            print(f"[{k}/{len(pendentes)}] {r['id']} | {nota} | restante ~{formatar_duracao(restante)}", flush=True)

    def relatorio(self):
        execucoes = ultimos_por_id(ler_jsonl(self.arq_execucoes))
        if not execucoes:
            print("Nenhuma execução encontrada.")
            return
        df = pd.DataFrame(execucoes)
        notas = ["naturalidade", "aderencia_genero", "coerencia"]
        julgamentos = pd.DataFrame([j for j in ultimos_por_id(ler_jsonl(self.arq_julgamentos)) if not j.get("erro")])
        if not julgamentos.empty:
            julgamentos = julgamentos[["id"] + notas + ["justificativa"]].rename(columns={"justificativa": "justificativa_juiz"})
            df = df.merge(julgamentos, on="id", how="left")
        for coluna in notas + ["justificativa_juiz"]:
            if coluna not in df:
                df[coluna] = None
        for coluna in notas + ["decodificacao_correta", "paragrafos_desalinhados"]:
            df[coluna] = df[coluna].astype(float)
        df["nota_media"] = df[notas].mean(axis=1)

        metricas = {
            "execucoes": ("id", "count"),
            "erros": ("erro", lambda s: s.notna().sum()),
            "taxa_decodificacao_correta": ("decodificacao_correta", "mean"),
            "taxa_palavras_decodificadas": ("taxa_palavras_decodificadas", "mean"),
            "taxa_insercao": ("taxa_insercao", "mean"),
            "media_tentativas_palavra": ("media_tentativas_palavra", "mean"),
            "timeouts_por_execucao": ("timeouts", "mean"),
            "taxa_paragrafos_desalinhados": ("paragrafos_desalinhados", "mean"),
            "tempo_medio_palavra_s": ("tempo_medio_palavra_s", "mean"),
            "tempo_total_medio_s": ("tempo_total_s", "mean"),
            "erro_medio_posicao": ("erro_medio_posicao", "mean"),
            "naturalidade": ("naturalidade", "mean"),
            "aderencia_genero": ("aderencia_genero", "mean"),
            "coerencia": ("coerencia", "mean"),
            "nota_media": ("nota_media", "mean"),
        }
        resumo_estrategia = df.groupby("estrategia").agg(**metricas).reset_index()
        resumo_estrategia.insert(1, "descricao", resumo_estrategia["estrategia"].map(ESTRATEGIAS))
        resumo_modelo = df.groupby(["estrategia", "modelo", "familia"]).agg(**metricas).reset_index()
        resumo_genero = df.groupby(["estrategia", "tipo", "genero"]).agg(**metricas).reset_index()

        palavras = [{"id": r["id"], "estrategia": r["estrategia"], "modelo": r["modelo"], "tipo": r["tipo"],
                     "genero": r["genero"], "mensagem_id": r["mensagem_id"], "repeticao": r["repeticao"], **s}
                    for r in execucoes for s in r.get("estatisticas") or []]

        caminhos = Counter()
        for r in execucoes:
            caminhos.update(r.get("p4_caminhos") or {})
        df_caminhos = pd.DataFrame([{"caminho": k, "paragrafos": v, "fracao": v / sum(caminhos.values())}
                                    for k, v in caminhos.items()])

        try:
            versao = httpx.get(f"{self.host}/api/version", timeout=15).json().get("version")
        except Exception:
            versao = "?"
        df_config = pd.DataFrame([
            ("Data do relatório", datetime.now().isoformat(timespec="seconds")),
            ("Primeira execução", df["data"].min()),
            ("Última execução", df["data"].max()),
            ("LLM", f"{descricao_llm(self.host)}, Ollama {versao}"),
            ("Modelos", ", ".join(c["modelo"] for c in self.modelos)),
            ("Mensagens", " | ".join(f"{m['id']}: {m['mensagem']} ({m['tema']})" for m in self.mensagens)),
            ("Repetições", self.repeticoes),
            ("Máx. tentativas por palavra", MAX_RETRIES),
            ("Timeout por geração (s)", TIMEOUT_SEGUNDOS),
            ("Temperatura / num_ctx", "0.9 / 2048"),
            ("Execuções ao mesmo tempo", self.simultaneos),
            ("LLM juiz", MODELO_JUIZ),
            ("Estratégias", " | ".join(f"{k}: {v}" for k, v in ESTRATEGIAS.items())),
            ("Posições", "P0: a LLM escolhe, e as posições vão no token | P1, P2 e P3: 3 a 20 | P4: 3 a 80 "
                         "(PBKDF2, senha fixa por mensagem)"),
        ], columns=["parametro", "valor"])

        colunas = ["id", "estrategia", "modelo", "familia", "tipo", "genero", "tema", "mensagem_id", "mensagem",
                   "repeticao", "n_palavras", "palavras_inseridas", "taxa_insercao", "decodificacao_correta",
                   "taxa_palavras_decodificadas", "mensagem_decodificada", "total_tentativas",
                   "media_tentativas_palavra", "timeouts", "palavras_repetidas", "n_paragrafos",
                   "paragrafos_desalinhados", "tempo_total_s", "tempo_medio_palavra_s", "media_palavras_paragrafo",
                   "erro_medio_posicao", "naturalidade", "aderencia_genero", "coerencia", "nota_media",
                   "justificativa_juiz", "erro", "data", "texto", "token"]
        abas = {
            "Resumo_Estrategia": resumo_estrategia,
            "Resumo_Modelo": resumo_modelo,
            "Resumo_Genero": resumo_genero,
            "Execucoes": df[[c for c in colunas if c in df]],
            "Palavras": pd.DataFrame(palavras),
            "P4_Caminhos": df_caminhos,
            "Comparacao_Local": self._comparacao_local(df),
            "Configuracao": df_config,
        }
        arquivo = os.path.join(self.pasta, f"relatorio_servidor_{datetime.now():%Y-%m-%d_%H%M}.xlsx")
        with pd.ExcelWriter(arquivo, engine="openpyxl") as writer:
            for nome, tabela in abas.items():
                tabela.to_excel(writer, sheet_name=nome, index=False)
            linha = 0
            for titulo, valor in [("% de palavras decodificadas corretamente", "taxa_palavras_decodificadas"),
                                  ("Tempo médio por palavra (s)", "tempo_medio_palavra_s"),
                                  ("Nota média do juiz (1-5)", "nota_media")]:
                pivo = df.pivot_table(index=["estrategia", "modelo"], columns="genero", values=valor, aggfunc="mean")
                pd.DataFrame([[titulo]]).to_excel(writer, sheet_name="Modelo_x_Genero", startrow=linha, index=False,
                                                  header=False)
                pivo.to_excel(writer, sheet_name="Modelo_x_Genero", startrow=linha + 1)
                linha += len(pivo) + 4
            formatar_planilhas(writer.book)
        print(f"Relatório salvo em: {arquivo}")

    def _comparacao_local(self, df):
        """P0 a P3 dos mesmos modelos no benchmark antigo (máquina local) ao lado dos resultados do servidor."""
        antigo = ultimos_por_id(ler_jsonl(os.path.join(PASTA_BENCHMARK_LOCAL, "execucoes.jsonl")))
        modelos = [c["modelo"] for c in self.modelos]
        antigo = pd.DataFrame([r for r in antigo if r["modelo"] in modelos and not r.get("erro")])
        if antigo.empty:
            return pd.DataFrame([{"aviso": f"{PASTA_BENCHMARK_LOCAL}/execucoes.jsonl não encontrado"}])
        antigo["decodificacao_correta"] = antigo["decodificacao_correta"].astype(float)
        medidas = {"taxa_decodificacao_correta": ("decodificacao_correta", "mean"),
                   "tempo_medio_palavra_s": ("tempo_medio_palavra_s", "mean"),
                   "execucoes": ("id", "count")}
        local = antigo.groupby(["estrategia", "modelo"]).agg(**medidas).add_suffix("_local")
        servidor = df[df["erro"].isna()].groupby(["estrategia", "modelo"]).agg(**medidas).add_suffix("_servidor")
        return local.join(servidor, how="outer").reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fase", nargs="?", choices=["verificar", "gerar", "julgar", "relatorio"])
    ap.add_argument("--rapido", action="store_true",
                    help="teste curto: 2 modelos, 1 gênero, M3, 1 repetição, em saidas_benchmark_servidor/rapido/")
    ap.add_argument("--estrategias", nargs="+", choices=list(ESTRATEGIAS), default=list(ESTRATEGIAS))
    ap.add_argument("--modelos", nargs="+", choices=[c["modelo"] for c in MODELOS], help="padrão: os 4")
    ap.add_argument("--llm", nargs="+", metavar="LLM", default=["servidor"],
                    help=AJUDA_LLM + ". Padrão: servidor, com a URL perguntada no terminal")
    ap.add_argument("--simultaneos", type=int, default=1,
                    help="execuções ao mesmo tempo (padrão 1). Com mais de 1 fica mais rápido, mas os tempos medidos "
                         "deixam de ser comparáveis com o benchmark antigo")
    args = ap.parse_args()

    host = ler_llm(args.llm) or "http://127.0.0.1:11434"
    modelos = [c for c in MODELOS if not args.modelos or c["modelo"] in args.modelos]
    generos = [(t, g) for t, info in TIPOS_TEXTUAIS.items() for g in info["generos"]]
    if args.rapido:
        bench = BenchmarkServidor(host, os.path.join(PASTA, "rapido"), modelos[:2] if not args.modelos else modelos,
                                  generos[:1], [m for m in MENSAGENS if m["id"] == "M3"], 1, args.estrategias,
                                  args.simultaneos)
    else:
        bench = BenchmarkServidor(host, PASTA, modelos, generos, MENSAGENS, REPETICOES, args.estrategias,
                                  args.simultaneos)

    fases = {"verificar": bench.verificar, "gerar": bench.gerar, "julgar": bench.julgar, "relatorio": bench.relatorio}
    try:
        for nome in [args.fase] if args.fase else list(fases):
            fases[nome]()
    except KeyboardInterrupt:
        print("\nParado. O que terminou está salvo; rode o mesmo comando para continuar de onde parou.")


if __name__ == "__main__":
    main()
