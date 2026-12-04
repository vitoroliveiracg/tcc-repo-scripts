"""
Interface web do P3: um servidor local que abre uma página no navegador.

Rode da raiz do repositório:
    python estegano/p3_controle_codigo/interface/interface.py              # abre http://127.0.0.1:8765
    python estegano/p3_controle_codigo/interface/interface.py --porta 9000 --sem-navegador

A página tem três abas: Codificar, Histórico e Decodificar. O servidor só aceita conexões do próprio computador
(127.0.0.1), e a mensagem não sai da máquina: a geração usa o Ollama local. Os resultados ficam em saidas_txt/,
na pasta de onde o servidor foi iniciado. Usa só a biblioteca padrão do Python, além das dependências do método.
"""
import argparse
import json
import os
import sys
import threading
import uuid
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from ollama import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # raiz do repositório (pacote estegano)
from estegano import ESTRATEGIAS, TIPOS_TEXTUAIS, EsteganografiaComSenha, decodificar, posicao_maxima  # noqa: E402

ESTRATEGIAS_DA_INTERFACE = ["P4", "P3v2", "P3"]  # A primeira é a padrão
MAX_TENTATIVAS = 5      # Mesmos parâmetros do benchmark
TIMEOUT_SEGUNDOS = 60
paralelo = 1              # Pedidos simultâneos ao Ollama no P4 (--paralelo); veja PEDIDOS_SIMULTANEOS em com_senha.py
PASTA_SAIDAS = "saidas_txt"
PAGINA = Path(__file__).with_name("pagina.html")

tarefas = {}
trava = threading.Lock()


# ====
# Funções usadas pelas rotas
# ====
def modelos_do_ollama():
    try:
        return [m.get("model", m.get("name", "")) for m in Client().list().get("models", [])]
    except Exception as e:
        print(f"Erro ao listar modelos (o Ollama está aberto?): {e}")
        return []


def think_do_modelo(modelo):
    """Como no benchmark: modelos com raciocínio rodam com ele desligado (muito mais rápido, mesmo resultado)."""
    try:
        return False if "thinking" in list(Client().show(modelo).capabilities or []) else None
    except Exception:
        return None


def codificar_em_segundo_plano(id_tarefa, dados):
    def progresso(i, n):
        with trava:
            tarefas[id_tarefa].update(feito=i, total=n)

    try:
        est = EsteganografiaComSenha(dados["modelo"], dados["estrategia"], max_tentativas=MAX_TENTATIVAS,
                                     timeout_seconds=TIMEOUT_SEGUNDOS, think=think_do_modelo(dados["modelo"]),
                                     paralelo=paralelo)
        texto = est.codificar(dados["mensagem"], dados["senha"], dados["tema"], dados["tipo"], dados["genero"],
                              progresso=progresso)
        na_posicao = sum(e["sucesso"] for e in est.estatisticas)
        os.makedirs(PASTA_SAIDAS, exist_ok=True)
        nome = f"saida_{dados['estrategia'].lower()}_{dados['modelo'].replace(':', '_')}_{uuid.uuid4().hex[:6]}.json"
        saida = {
            "modelo": dados["modelo"],
            "estrategia": dados["estrategia"],
            "mensagem_original": dados["mensagem"],
            "senha": dados["senha"],
            "tema": dados["tema"],
            "tipo_textual": dados["tipo"],
            "genero_textual": dados["genero"],
            "texto_gerado": texto,
            "palavras_na_posicao": f"{na_posicao}/{len(est.estatisticas)}",
            "posicoes": [e["posicao_alvo"] for e in est.estatisticas],
            "posicao_maxima": posicao_maxima(dados["estrategia"]),
            "data": datetime.now().isoformat(timespec="seconds"),
        }
        with open(os.path.join(PASTA_SAIDAS, nome), "w", encoding="utf-8") as f:
            json.dump(saida, f, indent=4, ensure_ascii=False)
        with trava:
            tarefas[id_tarefa].update(estado="pronto", resultado={**saida, "arquivo": nome})
    except Exception as e:
        with trava:
            tarefas[id_tarefa].update(estado="erro", erro=f"{type(e).__name__}: {e}")


def validar_codificacao(dados):
    faltando = [c for c in ("modelo", "estrategia", "tema", "tipo", "genero", "mensagem", "senha")
                if not str(dados.get(c, "")).strip()]
    if faltando:
        return f"Preencha todos os campos: {', '.join(faltando)}."
    if dados["estrategia"] not in ESTRATEGIAS_DA_INTERFACE:
        return "Estratégia inválida."
    if dados["tipo"] not in TIPOS_TEXTUAIS or dados["genero"] not in TIPOS_TEXTUAIS[dados["tipo"]]["generos"]:
        return "Tipo ou gênero textual inválido."
    return None


def historico():
    if not os.path.isdir(PASTA_SAIDAS):
        return []
    itens = []
    for nome in os.listdir(PASTA_SAIDAS):
        caminho = os.path.join(PASTA_SAIDAS, nome)
        if not nome.endswith(".json"):
            continue
        try:
            with open(caminho, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        itens.append({"arquivo": nome, "modelo": d.get("modelo", "-"), "estrategia": d.get("estrategia", "P0"),
                      "mensagem": d.get("mensagem_original", ""), "genero": d.get("genero_textual", "-"),
                      "modificado": os.path.getmtime(caminho)})
    return sorted(itens, key=lambda i: i["modificado"], reverse=True)


def ler_do_historico(nome):
    nome = os.path.basename(nome)  # Impede ler arquivos fora de saidas_txt/
    caminho = os.path.join(PASTA_SAIDAS, nome)
    if not nome.endswith(".json") or not os.path.isfile(caminho):
        return None
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


# ====
# Servidor
# ====
class Rotas(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Sem log de cada requisição no terminal

    def _json(self, dados, status=HTTPStatus.OK):
        corpo = json.dumps(dados, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def _corpo(self):
        tamanho = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(tamanho) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            corpo = PAGINA.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)
        elif self.path == "/api/opcoes":
            self._json({
                "modelos": modelos_do_ollama(),
                "tipos": {t: list(v["generos"]) for t, v in TIPOS_TEXTUAIS.items()},
                "estrategias": [{"id": e, "descricao": ESTRATEGIAS[e], "posicao_maxima": posicao_maxima(e)}
                                for e in ESTRATEGIAS_DA_INTERFACE],
            })
        elif self.path.startswith("/api/tarefa/"):
            with trava:
                tarefa = dict(tarefas.get(self.path.rsplit("/", 1)[-1], {}))
            self._json(tarefa if tarefa else {"erro": "Tarefa não encontrada."},
                       HTTPStatus.OK if tarefa else HTTPStatus.NOT_FOUND)
        elif self.path == "/api/historico":
            self._json(historico())
        elif self.path.startswith("/api/historico/"):
            dados = ler_do_historico(unquote(self.path.rsplit("/", 1)[-1]))
            self._json(dados if dados else {"erro": "Arquivo não encontrado."},
                       HTTPStatus.OK if dados else HTTPStatus.NOT_FOUND)
        else:
            self._json({"erro": "Rota não encontrada."}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        try:
            dados = self._corpo()
        except (ValueError, json.JSONDecodeError):
            return self._json({"erro": "Requisição inválida."}, HTTPStatus.BAD_REQUEST)
        if self.path == "/api/codificar":
            erro = validar_codificacao(dados)
            if erro:
                return self._json({"erro": erro}, HTTPStatus.BAD_REQUEST)
            dados = {c: str(dados[c]).strip() if c != "senha" else str(dados[c]) for c in
                     ("modelo", "estrategia", "tema", "tipo", "genero", "mensagem", "senha")}
            id_tarefa = uuid.uuid4().hex
            with trava:
                tarefas[id_tarefa] = {"estado": "rodando", "feito": 0, "total": len(dados["mensagem"].split())}
            threading.Thread(target=codificar_em_segundo_plano, args=(id_tarefa, dados), daemon=True).start()
            self._json({"tarefa": id_tarefa})
        elif self.path == "/api/decodificar":
            texto, senha = str(dados.get("texto", "")).strip(), str(dados.get("senha", ""))
            if not texto or not senha:
                return self._json({"erro": "Preencha o texto e a senha."}, HTTPStatus.BAD_REQUEST)
            # A decodificação não usa o LLM: só refaz as posições a partir da senha
            # A faixa de posições depende da versão do método (P4: 3 a 80; as outras: 3 a 20)
            self._json({"mensagem": decodificar(texto, senha, posicao_maxima(str(dados.get("estrategia", ""))))})
        else:
            self._json({"erro": "Rota não encontrada."}, HTTPStatus.NOT_FOUND)


def main():
    ap = argparse.ArgumentParser(description="Interface web do P4, P3 v2 e P3 (servidor local).")
    ap.add_argument("--porta", type=int, default=8765)
    ap.add_argument("--sem-navegador", action="store_true", help="não abre o navegador automaticamente")
    ap.add_argument("--paralelo", type=int, default=1,
                    help="pedidos simultâneos ao Ollama no P4 (padrão 1; use 2 só se o modelo couber inteiro na "
                         "placa de vídeo e o Ollama tiver OLLAMA_NUM_PARALLEL >= 2)")
    args = ap.parse_args()
    global paralelo
    paralelo = max(1, args.paralelo)
    servidor = ThreadingHTTPServer(("127.0.0.1", args.porta), Rotas)
    endereco = f"http://127.0.0.1:{args.porta}"
    print(f"Interface no ar em {endereco} (Ctrl+C para encerrar). Os resultados ficam em {os.path.abspath(PASTA_SAIDAS)}")
    if not args.sem_navegador:
        webbrowser.open(endereco)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando.")
        servidor.server_close()


if __name__ == "__main__":
    main()
