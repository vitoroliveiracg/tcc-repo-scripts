import argparse
import json
import os
import re
import sys
import time
from datetime import datetime

import httpx
import pandas as pd
from ollama import Client

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raiz do repositório (pacote estegano)
from estegano import TIPOS_TEXTUAIS, EsteganografiaComSenha, OllamaChat
from estegano import decodificar as decodificar_senha

# ====
# Configuração
# ====
CANDIDATOS = [
    # Já instalados
    {"modelo": "llama3:latest", "familia": "Llama", "raciocinio": False,
     "motivo": "Instalado. Llama 3 8B da Meta, modelo base usado desde o início do projeto."},
    {"modelo": "gemma3:4b", "familia": "Gemma", "raciocinio": False,
     "motivo": "Instalado. Gemma 3 4B do Google, padrão da classe OllamaChat."},
    {"modelo": "qwen3.5:4b", "familia": "Qwen", "raciocinio": True,
     "motivo": "Instalado. Qwen 3.5 4B da Alibaba, geração mais recente do Qwen, com raciocínio híbrido."},
    {"modelo": "qwen3.5:9b", "familia": "Qwen", "raciocinio": True,
     "motivo": "Instalado. Qwen 3.5 9B, maior modelo da faixa, com raciocínio híbrido."},
    {"modelo": "deepseek-r1:7b", "familia": "DeepSeek", "raciocinio": True,
     "motivo": "Instalado. DeepSeek-R1 destilado em Qwen 2.5 7B, modelo de raciocínio."},
    {"modelo": "deepseek-r1:8b", "familia": "DeepSeek", "raciocinio": True,
     "motivo": "Instalado. DeepSeek-R1 destilado em Llama/Qwen 8B, modelo de raciocínio."},
    # Baixados para o benchmark
    {"modelo": "llama3.1:8b", "familia": "Llama", "raciocinio": False,
     "motivo": "Sucessor do Llama 3, com melhor suporte multilíngue (inclui português)."},
    {"modelo": "llama3.2:3b", "familia": "Llama", "raciocinio": False,
     "motivo": "Llama pequeno, permite avaliar o efeito do tamanho do modelo."},
    {"modelo": "qwen3:8b", "familia": "Qwen", "raciocinio": True,
     "motivo": "Geração anterior ao Qwen 3.5, com raciocínio híbrido."},
    {"modelo": "gemma2:9b", "familia": "Gemma", "raciocinio": False,
     "motivo": "Gemma 2 9B, maior Gemma da faixa, conhecido pela boa escrita."},
    {"modelo": "gemma4:e4b", "familia": "Gemma", "raciocinio": True,
     "motivo": "Gemma 4 (mais recente do Google), com raciocínio, otimizado para hardware modesto."},
    {"modelo": "mistral:7b", "familia": "Mistral", "raciocinio": False,
     "motivo": "Mistral 7B, referência clássica entre os modelos abertos de 7B."},
    {"modelo": "ministral-3:8b", "familia": "Mistral", "raciocinio": False,
     "motivo": "Ministral 3 8B, geração mais recente da Mistral para uso local."},
    {"modelo": "phi4-mini:3.8b", "familia": "Phi", "raciocinio": False,
     "motivo": "Phi-4 mini da Microsoft, modelo pequeno com bom seguimento de instruções."},
    {"modelo": "granite4.1:8b", "familia": "Granite", "raciocinio": False,
     "motivo": "Granite 4.1 da IBM, foco em seguir instruções e suporte multilíngue."},
    {"modelo": "aya-expanse:8b", "familia": "Aya", "raciocinio": False,
     "motivo": "Aya Expanse da Cohere, treinado especificamente para 23 idiomas, incluindo português."},
]

MODELOS_POR_GRUPO = 5 # Cota: até 5 do grupo A + até 5 do grupo B
MAX_POR_FAMILIA = 2 # Regra de diversidade na seleção

MENSAGENS = [
    {"id": "M1", "mensagem": "reunião amanhã cedo na biblioteca", "tema": "Vida universitária"},
    {"id": "M2", "mensagem": "chave escondida embaixo do vaso azul", "tema": "Jardinagem"},
    {"id": "M3", "mensagem": "projeto aprovado parabéns equipe", "tema": "Tecnologia"},
]
REPETICOES = 3

# Eliminatória: 1 gênero de cada tipo, 1 mensagem, 1 repetição
GENEROS_PRESELECAO = [("Narrativo", "Conto"), ("Dissertativo", "Artigo de opinião")]

ESTRATEGIAS = {
    "P0": "Atual (LLM escolhe a posição + token)",
    "P1": "Senha (pedido direto da posição ao LLM)",
    "P2": "Senha (lista numerada)",
    "P3": "Senha (posição pelo código + continuação)",
}

MAX_RETRIES = 5
TIMEOUT_SEGUNDOS = 60

MODELO_JUIZ = "gemma3:12b" # Fora dos candidatos, para nenhum modelo avaliar a si mesmo
TIMEOUT_JUIZ = 300

PASTA = "saidas_benchmark"

# Teste de fumaça (--rapido)
RAPIDO_CANDIDATOS = ["gemma3:4b", "qwen3.5:4b"]


# ====
# Utilidades
# ====
def ler_jsonl(caminho):
    if not os.path.exists(caminho):
        return []
    with open(caminho, "r", encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def ultimos_por_id(registros):
    """Mantém só o registro mais recente de cada id (uma execução com erro pode ser refeita depois)."""
    return list({r["id"]: r for r in registros}.values())


def anexar_jsonl(caminho, registro):
    with open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def limpar(palavra):
    return re.sub(r'[^\w]', '', palavra).lower()


def configuracoes(candidato):
    """Retorna as configurações (grupo, think) de um candidato."""
    if candidato["raciocinio"]:
        return [("B", False)]
    return [("A", None)]


def modelos_instalados(client):
    return {m.model for m in client.list().models}


def descarregar(client, modelo):
    try:
        client.generate(model=modelo, prompt='', keep_alive=0)
    except Exception:
        pass


ESQUEMA_JUIZ = {
    "type": "object",
    "properties": {
        "naturalidade": {"type": "integer", "minimum": 1, "maximum": 5},
        "aderencia_genero": {"type": "integer", "minimum": 1, "maximum": 5},
        "coerencia": {"type": "integer", "minimum": 1, "maximum": 5},
        "justificativa": {"type": "string"},
    },
    "required": ["naturalidade", "aderencia_genero", "coerencia", "justificativa"],
}


def julgar_texto(juiz, registro):
    """Notas do LLM juiz para um texto. Usado também pelo experimento_chave, para as notas serem comparáveis."""
    descricao_genero = TIPOS_TEXTUAIS[registro["tipo"]]["generos"][registro["genero"]]
    prompt = (
        "Você é um avaliador de textos em português brasileiro. Avalie o texto abaixo e dê notas inteiras de 1 a 5:\n"
        "- naturalidade: o texto soa fluido e escrito por um humano, sem palavras forçadas ou fora de contexto?\n"
        f"- aderencia_genero: o texto segue o tipo {registro['tipo']} e o gênero {registro['genero']} ({descricao_genero})?\n"
        f"- coerencia: os parágrafos formam um texto coeso e coerente sobre o tema '{registro['tema']}'?\n"
        "Responda apenas com o JSON pedido e uma justificativa curta.\n\n"
        f"TEXTO:\n{registro['texto']}"
    )
    julgamento = {"id": registro["id"], "juiz": MODELO_JUIZ, "erro": None}
    try:
        resposta = juiz.chat(model=MODELO_JUIZ, messages=[{"role": "user", "content": prompt}], format=ESQUEMA_JUIZ, options={"temperature": 0, "num_ctx": 4096})
        julgamento.update(json.loads(resposta.message.content))
    except Exception as e:
        julgamento["erro"] = f"{type(e).__name__}: {e}"
    return julgamento


def senha_da_mensagem(msg):
    """Senha fixa por mensagem (a mesma do experimento_chave): todos os modelos recebem as mesmas posições."""
    return f"senha-tcc-{msg['id']}"


def erro_medio_posicao(stats):
    """Distância média entre a posição pedida e a obtida; None no P0 (o LLM escolhe a posição)."""
    pares = [(s["posicao_alvo"], s["posicao_obtida"]) for s in stats if s.get("posicao_alvo") is not None and (s.get("posicao_obtida") or -1) > 0]
    return round(sum(abs(o - a) for a, o in pares) / len(pares), 2) if pares else None


def id_execucao(modelo, grupo, estrategia, genero, mensagem_id, repeticao):
    return f"{modelo}|{grupo}|{estrategia}|{genero}|{mensagem_id}|{repeticao}"


def formatar_duracao(segundos):
    h, resto = divmod(int(segundos), 3600)
    return f"{h}h{resto // 60:02d}min"


class Benchmark:
    def __init__(self, pasta, candidatos, mensagens, repeticoes, rapido=False):
        self.pasta = pasta
        self.candidatos = candidatos
        self.mensagens = mensagens
        self.repeticoes = repeticoes
        self.rapido = rapido
        self.estrategias = list(ESTRATEGIAS)
        self.client = Client()
        os.makedirs(pasta, exist_ok=True)

        self.arq_preselecao = os.path.join(pasta, "preselecao.jsonl")
        self.arq_selecao = os.path.join(pasta, "selecao_modelos.json")
        self.arq_execucoes = os.path.join(pasta, "execucoes.jsonl")
        self.arq_julgamentos = os.path.join(pasta, "julgamentos.jsonl")
        self.arq_modelos_info = os.path.join(pasta, "modelos_info.json")

    # ====
    # Fase 1: baixar
    # ====
    def baixar(self):
        print(f"\n{'='*60}\nFASE 1: download dos candidatos\n{'='*60}")
        instalados = modelos_instalados(self.client)
        for c in self.candidatos:
            if c["modelo"] in instalados:
                print(f"[ok] {c['modelo']} já instalado")
                continue
            print(f"[..] Baixando {c['modelo']}")
            try:
                ultimo = -10
                for p in self.client.pull(c["modelo"], stream=True):
                    if p.total and p.completed:
                        pct = int(p.completed * 100 / p.total)
                        if pct >= ultimo + 10:
                            print(f"     {pct}%")
                            ultimo = pct
                print(f"[ok] {c['modelo']} baixado")
            except Exception as e:
                print(f"[ERRO] {c['modelo']}: {e}")

        # Informações dos modelos (tamanho, quantização, capacidades)
        info = {}
        for c in self.candidatos:
            try:
                s = self.client.show(c["modelo"])
                capacidades = list(s.capabilities or [])
                info[c["modelo"]] = {
                    "parametros": s.details.parameter_size,
                    "quantizacao": s.details.quantization_level,
                    "capacidades": capacidades,
                }
                if "thinking" in capacidades and not c["raciocinio"]:
                    print(f"[aviso] {c['modelo']} tem raciocínio, mas está marcado como grupo A em CANDIDATOS")
            except Exception as e:
                info[c["modelo"]] = {"erro": str(e)}
        with open(self.arq_modelos_info, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=4, ensure_ascii=False)

    # ====
    # Execução de um teste
    # ====
    def executar(self, modelo, grupo, think, estrategia, tipo, genero, msg, repeticao, fase):
        timeout = TIMEOUT_SEGUNDOS
        palavras_originais = msg["mensagem"].split()
        registro = {
            "id": id_execucao(modelo, grupo, estrategia, genero, msg["id"], repeticao),
            "fase": fase,
            "estrategia": estrategia,
            "data": datetime.now().isoformat(timespec="seconds"),
            "modelo": modelo,
            "familia": next(c["familia"] for c in self.candidatos if c["modelo"] == modelo),
            "grupo": grupo,
            "raciocinio": {None: "sem suporte", False: "desligado", True: "ligado"}[think],
            "tipo": tipo,
            "genero": genero,
            "mensagem_id": msg["id"],
            "mensagem": msg["mensagem"],
            "tema": msg["tema"],
            "repeticao": repeticao,
            "n_palavras": len(palavras_originais),
            "timeout_s": timeout,
            "max_retries": MAX_RETRIES,
            "erro": None,
        }
        inicio = time.time()
        try:
            if estrategia != "P0":
                senha = senha_da_mensagem(msg)
                est = EsteganografiaComSenha(modelo, estrategia, MAX_RETRIES, timeout, think)
                texto = est.codificar(msg["mensagem"], senha, msg["tema"], tipo, genero)
                decodificada = decodificar_senha(texto, senha)
                stats, token = est.estatisticas, None
            else:
                olChat = OllamaChat(modelo, max_retries=MAX_RETRIES, timeout_seconds=timeout, think=think, verbose=False)
                olChat.model_client = Client(timeout=timeout) # Modelo já carregado pelo aquecimento
                texto, token = olChat.encode_message(msg["mensagem"], msg["tema"], tipo, genero)
                decodificada = olChat.decode_message(texto, token)
                stats = olChat.estatisticas
        except Exception as e:
            registro["erro"] = f"{type(e).__name__}: {e}"
            registro["tempo_total_s"] = round(time.time() - inicio, 2)
            return registro

        palavras_decod = decodificada.split()
        acertos = sum(1 for o, d in zip(palavras_originais, palavras_decod) if limpar(o) == limpar(d))
        paragrafos = [p for p in texto.split("\n\n") if p.strip()]
        n = len(palavras_originais)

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
            # Distância média entre a posição pedida e a obtida (só nas estratégias com senha)
            "erro_medio_posicao": erro_medio_posicao(stats),
            "texto": texto,
            "token": token,
            "estatisticas": stats,
        })
        return registro

    def rodar_bateria(self, arquivo, fase, modelos, generos, mensagens, repeticoes, estrategias=("P0",)):
        """Executa todas as combinações que ainda não estão no arquivo."""
        feitos = {r["id"] for r in ler_jsonl(arquivo) if not r["erro"]} # Execuções com erro são refeitas
        tarefas = []
        for modelo in modelos:
            candidato = next(c for c in self.candidatos if c["modelo"] == modelo)
            for grupo, think in configuracoes(candidato):
                for estrategia in estrategias:
                    for tipo, genero in generos:
                        for msg in mensagens:
                            for rep in range(1, repeticoes + 1):
                                if id_execucao(modelo, grupo, estrategia, genero, msg["id"], rep) not in feitos:
                                    tarefas.append((modelo, grupo, think, estrategia, tipo, genero, msg, rep))

        total = len(tarefas)
        print(f"{len(feitos)} execuções já feitas, {total} pendentes.")
        if not total:
            return

        inicio = time.time()
        modelo_carregado = None
        for k, (modelo, grupo, think, estrategia, tipo, genero, msg, rep) in enumerate(tarefas, 1):
            if modelo != modelo_carregado:
                if modelo_carregado:
                    descarregar(self.client, modelo_carregado)
                print(f"\n>>> Carregando {modelo}...")
                try:
                    self.client.generate(model=modelo, prompt='') # Aquecimento, fora da medição
                except Exception as e:
                    print(f"[ERRO] Não foi possível carregar {modelo}: {e}")
                modelo_carregado = modelo

            decorrido = time.time() - inicio
            eta = decorrido / (k - 1) * (total - k + 1) if k > 1 else 0
            print(f"\n[{k}/{total}] {modelo} | grupo {grupo} | {estrategia} | {genero} | {msg['id']} | rep {rep}" f" | decorrido {formatar_duracao(decorrido)} | restante ~{formatar_duracao(eta)}")

            registro = self.executar(modelo, grupo, think, estrategia, tipo, genero, msg, rep, fase)
            anexar_jsonl(arquivo, registro)
            if registro["erro"]:
                print(f"    ERRO: {registro['erro']}")
            else:
                print(f"    decodificada: '{registro['mensagem_decodificada']}' | " f"correta: {registro['decodificacao_correta']} | {registro['tempo_total_s']}s")

        if modelo_carregado:
            descarregar(self.client, modelo_carregado)

    # ====
    # Fase 2: pré-seleção
    # ====
    def preselecionar(self, refazer=False):
        print(f"\n{'='*60}\nFASE 2: eliminatória\n{'='*60}")
        if os.path.exists(self.arq_selecao) and not refazer:
            print(f"{self.arq_selecao} já existe (use --refazer-selecao para recalcular). Pulando.")
            return

        instalados = modelos_instalados(self.client)
        disponiveis = [c["modelo"] for c in self.candidatos if c["modelo"] in instalados]
        generos = GENEROS_PRESELECAO[:1] if self.rapido else GENEROS_PRESELECAO
        self.rodar_bateria(self.arq_preselecao, "preselecao", disponiveis, generos, self.mensagens[:1], 1)

        df = pd.DataFrame(ultimos_por_id(ler_jsonl(self.arq_preselecao)))
        if not df.empty:
            df = df[df["grupo"].isin(["A", "B"])] # Ignora execuções antigas com raciocínio ligado
        selecao = []
        for c in self.candidatos:
            item = {**c, "selecionado": False, "pontuacao": None, "posicao": None}
            if c["modelo"] not in instalados:
                item["justificativa"] = ("Descartado: o modelo não pôde ser baixado " "(pode exigir uma versão mais nova do Ollama).")
                selecao.append(item)
                continue
            linhas = df[df["modelo"] == c["modelo"]] if not df.empty else df
            ok = linhas[linhas["erro"].isna()] if not linhas.empty else linhas
            if ok.empty:
                erro = linhas["erro"].dropna().iloc[0] if not linhas.empty else "sem execuções"
                item["justificativa"] = f"Descartado: todas as execuções falharam ({erro})."
                selecao.append(item)
                continue
            item.update({
                "taxa_decodificacao": ok["taxa_palavras_decodificadas"].mean(),
                "media_tentativas": ok["media_tentativas_palavra"].mean(),
                "taxa_timeouts": ok["timeouts"].sum() / ok["total_tentativas"].sum(),
                "tempo_medio_palavra_s": ok["tempo_medio_palavra_s"].mean(),
            })
            selecao.append(item)

        # Pontuação: decodificação (60%), tentativas (20%), timeouts (10%) e velocidade relativa no grupo (10%)
        for raciocinio in (False, True):
            grupo = [s for s in selecao if s["raciocinio"] == raciocinio and "taxa_decodificacao" in s]
            if not grupo:
                continue
            menor_tempo = min(s["tempo_medio_palavra_s"] for s in grupo)
            for s in grupo:
                s["pontuacao"] = round(
                    0.6 * s["taxa_decodificacao"]
                    + 0.2 * (1 / s["media_tentativas"])
                    + 0.1 * (1 - s["taxa_timeouts"])
                    + 0.1 * (menor_tempo / s["tempo_medio_palavra_s"] if s["tempo_medio_palavra_s"] else 0), 4)
            grupo.sort(key=lambda s: s["pontuacao"], reverse=True)

            cota = 1 if self.rapido else MODELOS_POR_GRUPO
            nome_grupo = "B (raciocínio desligado)" if raciocinio else "A (sem raciocínio)"
            por_familia = {}
            escolhidos = []
            for pos, s in enumerate(grupo, 1):
                s["posicao"] = pos
                resumo = (f"pontuação {s['pontuacao']:.3f}; decodificação {s['taxa_decodificacao']:.0%}, " f"{s['media_tentativas']:.2f} tentativas/palavra, {s['tempo_medio_palavra_s']:.1f}s/palavra")
                if len(escolhidos) >= cota:
                    corte = escolhidos[-1]["pontuacao"]
                    s["justificativa"] = (f"Descartado: {pos}º do grupo {nome_grupo} ({resumo}), " f"abaixo do último selecionado ({corte:.3f}).")
                elif por_familia.get(s["familia"], 0) >= MAX_POR_FAMILIA:
                    s["justificativa"] = (f"Descartado: {pos}º do grupo {nome_grupo} ({resumo}), mas a família " f"{s['familia']} já tem {MAX_POR_FAMILIA} modelos com pontuação maior.")
                else:
                    s["selecionado"] = True
                    escolhidos.append(s)
                    por_familia[s["familia"]] = por_familia.get(s["familia"], 0) + 1
                    s["justificativa"] = f"Selecionado: {pos}º do grupo {nome_grupo} ({resumo}). {s['motivo']}"

        with open(self.arq_selecao, "w", encoding="utf-8") as f:
            json.dump(selecao, f, indent=4, ensure_ascii=False)

        print("\nResultado da seleção:")
        for s in selecao:
            print(f"  [{'X' if s['selecionado'] else ' '}] {s['modelo']:<18} {s['justificativa']}")
        print(f"\nSeleção salva em {self.arq_selecao}. Edite o campo 'selecionado' se quiser ajustar.")

    # ====
    # Fase 3: gerar
    # ====
    def gerar(self):
        print(f"\n{'='*60}\nFASE 3: bateria completa ({', '.join(self.estrategias)})\n{'='*60}")
        with open(self.arq_selecao, "r", encoding="utf-8") as f:
            selecionados = [s["modelo"] for s in json.load(f) if s["selecionado"]]
        print(f"Modelos: {', '.join(selecionados)}")

        generos = [(t, g) for t, info in TIPOS_TEXTUAIS.items() for g in info["generos"]]
        if self.rapido:
            generos = generos[:1]
        self.rodar_bateria(self.arq_execucoes, "benchmark", selecionados, generos, self.mensagens, self.repeticoes, self.estrategias)

    # ====
    # Fase 4: julgar
    # ====
    def julgar(self):
        print(f"\n{'='*60}\nFASE 4: LLM juiz ({MODELO_JUIZ})\n{'='*60}")
        julgados = {j["id"] for j in ler_jsonl(self.arq_julgamentos)}
        pendentes = [r for r in ler_jsonl(self.arq_execucoes) if r["id"] not in julgados and not r["erro"] and r.get("texto", "").strip()]
        print(f"{len(julgados)} já julgadas, {len(pendentes)} pendentes.")
        if not pendentes:
            return

        if MODELO_JUIZ not in modelos_instalados(self.client):
            print(f"Baixando o juiz {MODELO_JUIZ}...")
            self.client.pull(MODELO_JUIZ)
        juiz = Client(timeout=TIMEOUT_JUIZ)
        self.client.generate(model=MODELO_JUIZ, prompt='')

        inicio = time.time()
        for k, r in enumerate(pendentes, 1):
            print(f"[{k}/{len(pendentes)}] {r['id']} | restante "
                  f"~{formatar_duracao((time.time() - inicio) / (k - 1) * (len(pendentes) - k + 1)) if k > 1 else '?'}")
            anexar_jsonl(self.arq_julgamentos, julgar_texto(juiz, r))
        descarregar(self.client, MODELO_JUIZ)

    # ====
    # Fase 5: relatório
    # ====
    def relatorio(self):
        print(f"\n{'='*60}\nFASE 5: relatório Excel\n{'='*60}")
        execucoes = ultimos_por_id(ler_jsonl(self.arq_execucoes))
        if not execucoes:
            print("Nenhuma execução encontrada.")
            return

        df = pd.DataFrame(execucoes)
        if "estrategia" not in df:
            df["estrategia"] = "P0"
        df["estrategia"] = df["estrategia"].fillna("P0")
        # Execuções anteriores à métrica de posição: calcula a partir das estatísticas por palavra
        df["erro_medio_posicao"] = [r.get("erro_medio_posicao", erro_medio_posicao(r.get("estatisticas") or []))
                                    for r in execucoes]
        df["origem"] = [r.get("origem", "benchmark") for r in execucoes]
        julgamentos = pd.DataFrame(ler_jsonl(self.arq_julgamentos))
        notas = ["naturalidade", "aderencia_genero", "coerencia"]
        if not julgamentos.empty:
            julgamentos = julgamentos.drop_duplicates("id", keep="last")
            julgamentos = julgamentos[["id"] + notas + ["justificativa"]].rename(columns={"justificativa": "justificativa_juiz"})
            df = df.merge(julgamentos, on="id", how="left")
        for n in notas + ["justificativa_juiz"]:
            if n not in df:
                df[n] = None
        df["nota_media"] = df[notas].astype(float).mean(axis=1)

        palavras = []
        for r in execucoes:
            for s in r.get("estatisticas") or []:
                palavras.append({"id": r["id"], "estrategia": r.get("estrategia", "P0"),
                                 "modelo": r["modelo"], "grupo": r["grupo"],
                                 "tipo": r["tipo"], "genero": r["genero"], "mensagem_id": r["mensagem_id"],
                                 "repeticao": r["repeticao"], **s})
        df_palavras = pd.DataFrame(palavras)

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
        for col in ["decodificacao_correta", "paragrafos_desalinhados"]:
            df[col] = df[col].astype(float)
        for n in notas:
            df[n] = df[n].astype(float)

        resumo_estrategia = df.groupby("estrategia").agg(**metricas).reset_index()
        resumo_estrategia.insert(1, "descricao", resumo_estrategia["estrategia"].map(ESTRATEGIAS))
        resumo_grupo = df.groupby(["estrategia", "grupo"]).agg(**metricas).reset_index()
        resumo_modelo = df.groupby(["estrategia", "grupo", "modelo", "familia"]).agg(**metricas).reset_index()
        resumo_modelo["ranking_no_grupo"] = resumo_modelo.groupby(["estrategia", "grupo"])["taxa_palavras_decodificadas"] \
            .rank(ascending=False, method="min").astype("Int64")
        resumo_modelo = resumo_modelo.sort_values(["estrategia", "grupo", "ranking_no_grupo"])
        resumo_genero = df.groupby(["estrategia", "tipo", "genero"]).agg(**metricas).reset_index()

        # Comparação pareada P3 - P0 (mesmo modelo, gênero, mensagem e repetição)
        comparaveis = ["decodificacao_correta", "taxa_palavras_decodificadas", "media_tentativas_palavra",
                       "tempo_medio_palavra_s", "naturalidade", "aderencia_genero", "coerencia", "nota_media"]
        p0_p3 = []
        if {"P0", "P3"} <= set(df["estrategia"]):
            for nivel, chaves in [("modelo", ["modelo"]), ("genero", ["tipo", "genero"])]:
                medias = df.groupby(chaves + ["estrategia"])[comparaveis].mean().unstack("estrategia")
                for chave, linha in medias.iterrows():
                    item = {"nivel": nivel, "valor": " / ".join(chave) if isinstance(chave, tuple) else chave}
                    for m in comparaveis:
                        item[f"{m}_P0"] = linha.get((m, "P0"))
                        item[f"{m}_P3"] = linha.get((m, "P3"))
                        item[f"delta_{m}"] = item[f"{m}_P3"] - item[f"{m}_P0"]
                    p0_p3.append(item)
        df_p0_p3 = pd.DataFrame(p0_p3)

        selecao = []
        if os.path.exists(self.arq_selecao):
            with open(self.arq_selecao, "r", encoding="utf-8") as f:
                selecao = json.load(f)
        info = {}
        if os.path.exists(self.arq_modelos_info):
            with open(self.arq_modelos_info, "r", encoding="utf-8") as f:
                info = json.load(f)
        df_selecao = pd.DataFrame([{
            "modelo": s["modelo"], "familia": s["familia"],
            "parametros": info.get(s["modelo"], {}).get("parametros"),
            "quantizacao": info.get(s["modelo"], {}).get("quantizacao"),
            "raciocinio": s["raciocinio"], "selecionado": s["selecionado"],
            "posicao_no_grupo": s.get("posicao"), "pontuacao": s.get("pontuacao"),
            "taxa_decodificacao": s.get("taxa_decodificacao"), "media_tentativas": s.get("media_tentativas"),
            "taxa_timeouts": s.get("taxa_timeouts"), "tempo_medio_palavra_s": s.get("tempo_medio_palavra_s"),
            "justificativa": s.get("justificativa"),
        } for s in selecao])

        try:
            versao_ollama = httpx.get("http://localhost:11434/api/version").json().get("version")
        except Exception:
            versao_ollama = "?"
        df_config = pd.DataFrame([
            ("Data do relatório", datetime.now().isoformat(timespec="seconds")),
            ("Primeira execução", df["data"].min()),
            ("Última execução", df["data"].max()),
            ("Versão do Ollama", versao_ollama),
            ("Mensagens", " | ".join(f"{m['id']}: {m['mensagem']} ({m['tema']})" for m in self.mensagens)),
            ("Repetições", self.repeticoes),
            ("Máx. tentativas por palavra", MAX_RETRIES),
            ("Timeout por geração (s)", TIMEOUT_SEGUNDOS),
            ("Temperatura / num_ctx", "0.9 / 2048"),
            ("LLM juiz", MODELO_JUIZ),
            ("Grupos", "A: sem suporte a raciocínio | B: com raciocínio, desligado (think=False)"),
            ("Raciocínio ligado", "Não testado: no teste rápido, o qwen3.5:4b ficou ~90x mais lento sem ganho de acerto ou nota"),
            ("Estratégias", " | ".join(f"{k}: {v}" for k, v in ESTRATEGIAS.items())),
            ("Senha (P3)", "PBKDF2-HMAC-SHA256 (200.000 iterações) -> posições de 3 a 20; senha fixa por mensagem"),
            ("Pontuação da eliminatória", "60% decodificação + 20% 1/tentativas + 10% (1 - timeouts) + 10% velocidade relativa"),
        ], columns=["parametro", "valor"])

        colunas_execucoes = [
            "id", "estrategia", "grupo", "modelo", "familia", "raciocinio", "tipo", "genero", "tema", "mensagem_id", "mensagem",
            "repeticao", "n_palavras", "palavras_inseridas", "taxa_insercao", "decodificacao_correta",
            "taxa_palavras_decodificadas", "mensagem_decodificada", "total_tentativas", "media_tentativas_palavra",
            "timeouts", "palavras_repetidas", "n_paragrafos", "paragrafos_desalinhados", "tempo_total_s",
            "tempo_medio_palavra_s", "media_palavras_paragrafo", "erro_medio_posicao", "origem",
            "naturalidade", "aderencia_genero", "coerencia",
            "nota_media", "justificativa_juiz", "erro", "data", "texto", "token",
        ]
        df_exec = df[[c for c in colunas_execucoes if c in df]]

        arquivo = os.path.join(self.pasta, f"relatorio_benchmark_{datetime.now():%Y-%m-%d_%H%M}.xlsx")
        with pd.ExcelWriter(arquivo, engine="openpyxl") as writer:
            abas = {
                "Selecao_Modelos": df_selecao,
                "Execucoes": df_exec,
                "Palavras": df_palavras,
                "Resumo_Estrategia": resumo_estrategia,
                "P0_x_P3": df_p0_p3,
                "Resumo_Grupo": resumo_grupo,
                "Resumo_Modelo": resumo_modelo,
                "Resumo_Genero": resumo_genero,
                "Configuracao": df_config,
            }
            for nome, tabela in abas.items():
                tabela.to_excel(writer, sheet_name=nome, index=False)

            # Pivôs modelo x gênero, empilhados na mesma aba
            linha = 0
            for titulo, valor in [("% de palavras decodificadas corretamente", "taxa_palavras_decodificadas"),
                                  ("Tempo médio por palavra (s)", "tempo_medio_palavra_s"),
                                  ("Nota média do juiz (1-5)", "nota_media")]:
                pivo = df.pivot_table(index=["estrategia", "grupo", "modelo"], columns="genero", values=valor,
                                      aggfunc="mean")
                pd.DataFrame([[titulo]]).to_excel(writer, sheet_name="Modelo_x_Genero", startrow=linha,
                                                  index=False, header=False)
                pivo.to_excel(writer, sheet_name="Modelo_x_Genero", startrow=linha + 1)
                linha += len(pivo) + 4

            formatar_planilhas(writer.book)

        print(f"Relatório salvo em: {arquivo}")


def formatar_planilhas(livro):
    from openpyxl.styles import Font, Alignment

    for ws in livro.worksheets:
        if ws.title != "Modelo_x_Genero":
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for celula in ws[1]:
                celula.font = Font(bold=True)
        for coluna in ws.columns:
            cabecalho = str(coluna[0].value or "")
            largura = max(len(str(c.value)) if c.value is not None else 0 for c in coluna[:200])
            ws.column_dimensions[coluna[0].column_letter].width = min(max(largura, len(cabecalho)) + 2, 60)
            for c in coluna[1:]:
                if isinstance(c.value, float):
                    if cabecalho.startswith("taxa_") or "taxa_" in cabecalho:
                        c.number_format = "0.0%"
                    else:
                        c.number_format = "0.00"
                if cabecalho in ("texto", "justificativa", "justificativa_juiz"):
                    c.alignment = Alignment(wrap_text=False)


def main():
    parser = argparse.ArgumentParser(description="Benchmark dos modelos LLM por gênero textual.")
    parser.add_argument("fase", nargs="?", choices=["baixar", "preselecionar", "gerar", "julgar", "relatorio"],
                        help="Fase a executar. Sem fase, executa todas em sequência.")
    parser.add_argument("--rapido", action="store_true", help="Teste de fumaça com 2 modelos e poucas execuções.")
    parser.add_argument("--refazer-selecao", action="store_true", help="Recalcula selecao_modelos.json.")
    parser.add_argument("--estrategias", nargs="+", choices=list(ESTRATEGIAS), default=list(ESTRATEGIAS),
                        help="Estratégias da fase gerar (padrão: todas).")
    args = parser.parse_args()

    if args.rapido:
        bench = Benchmark(os.path.join(PASTA, "rapido"),
                          [c for c in CANDIDATOS if c["modelo"] in RAPIDO_CANDIDATOS],
                          [m for m in MENSAGENS if m["id"] == "M3"], 1, rapido=True)
    else:
        bench = Benchmark(PASTA, CANDIDATOS, MENSAGENS, REPETICOES)
    bench.estrategias = args.estrategias

    fases = {
        "baixar": bench.baixar,
        "preselecionar": lambda: bench.preselecionar(args.refazer_selecao),
        "gerar": bench.gerar,
        "julgar": bench.julgar,
        "relatorio": bench.relatorio,
    }
    for nome in ([args.fase] if args.fase else list(fases)):
        fases[nome]()


if __name__ == "__main__":
    main()
