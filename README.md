# Esteganografia textual com LLMs locais

Código do nosso TCC sobre esteganografia textual com grandes modelos de linguagem (LLMs) rodando no Ollama. Uma
mensagem secreta é escondida palavra por palavra num texto que a LLM escreve sobre um tema, um tipo e um gênero
textual escolhidos pelo usuário.

O método atual é o **P4**. A senha define a posição de cada palavra no seu parágrafo. A LLM escreve opções de frase
com a palavra, e o código escolhe a que deixa a palavra na posição certa. Para decodificar, basta o texto e a mesma
senha, sem a LLM.


## Organização

```
estegano/                    biblioteca com os métodos
├── comum/                   partes compartilhadas pelas versões
│   ├── tipos_textuais.py    catálogo de tipos e gêneros textuais (TIPOS_TEXTUAIS)
│   ├── chave.py             posições a partir da senha (PBKDF2) e decodificação
│   ├── texto.py             funções de texto
│   ├── com_senha.py         classes comum para P1, P2, P3 e P4 (EsteganografiaComSenha)
│   └── servidores.py        define se Ollama roda local ou no servidor de LLM
├── p0_token/                P0: a LLM escolhe a posição, que vai num token cifrado (Fernet)
├── p1_pedido_direto/        P1: a posição é pedida diretamente à LLM (proposta do TCC 1)
├── p2_lista_numerada/       P2: a LLM escreve uma palavra por linha numerada
├── p3_controle_codigo/      P3: o código corta o começo do parágrafo e insere a palavra
│   ├── estrategia.py        P3 como rodou no benchmark
│   └── estrategia_v2.py     P3 v2: começo em texto corrido e continuação por prefill
└── p4_frase_ancora/         P4: a LLM escreve opções de frase com a palavra e o código escolhe a que encaixa
interface/                   interface web do P4 (servidor em Python e página)
modelo_inicial_tcc1/         o modelo do TCC 1
experimentos/
├── experimento_senha/       primeiro experimento: P1, P2 e P3 comparados com o P0
├── benchmark/               benchmark com 9 modelos × 4 versões × 10 gêneros, e os gráficos
├── benchmark_servidor/      o mesmo benchmark no servidor de LLM, com 4 modelos e o P0 a P4
└── teste_p3v2/              textos de teste do P3 v2 e do P4, lado a lado com os do P3 do benchmark
implantacao/
└── esteganografia.service   serviço systemd para publicar a interface num servidor Linux (porta 80)
docs/
└── decisoes.md              decisões do P3 v2 e do P4, com as medições
```

| Versão | Quem decide a posição | Mensagens recuperadas no benchmark |
|---|---|---|
| P0 | A LLM (as posições vão num token cifrado) | 82,6% |
| P1 | A senha, pedindo a posição à LLM | 0,1% |
| P2 | A senha, com uma lista numerada | 35,8% |
| P3 | A senha, com o código controlando a posição | 98,9% |
| **P4** | **A senha, com a LLM escrevendo a frase e o código escolhendo** | ainda não rodou no benchmark |

O P4 veio da crítica da banca à naturalidade do P3, que corta o texto da LLM para inserir a palavra. Ele ainda não
rodou no benchmark. Nos nossos textos de teste, decodificou todas as mensagens (veja `docs/decisoes.md`).

## Como rodar

Antes de começar, escolha onde a LLM vai rodar:
- **na própria máquina:** o Ollama fica instalado no seu computador, com os modelos baixados nele. Precisa de espaço
  em disco (de 3 a 6 GB por modelo) e, de preferência, de uma placa de vídeo;
- **num servidor de LLM** (um Ollama acessado pela rede): a LLM roda lá, e o seu computador só manda os pedidos. Não
  precisa instalar o Ollama nem baixar modelos, mas precisa da URL do servidor e de acesso a ele pela rede.

Nos dois casos, o projeto roda no seu computador com Python 3.10 ou mais novo (nós usamos o 3.14). Os passos 1, 2 e 4 são iguais para os dois casos. Só o passo 3 muda.

### 1. Baixar o projeto

Windows (PowerShell) e Linux:

```
git clone https://github.com/vitoroliveiracg/tcc-repo-scripts.git
cd tcc-repo-scripts
```

### 2. Criar o ambiente virtual do Python (venv)


**Windows (PowerShell),** na pasta `tcc-repo-scripts`:

```
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

- Se o PowerShell recusar o `Activate.ps1` dizendo que a execução de scripts está desabilitada, rode uma vez
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` e ative de novo.
- No Prompt de Comando (cmd), a ativação é `.venv\Scripts\activate.bat`.
- Se o comando `py` não existir, use `python` no lugar dele.

**Linux,** na pasta `tcc-repo-scripts`:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Se o primeiro comando reclamar que falta o `ensurepip` ou o venv, instale o pacote e repita:
  `sudo apt install python3-venv` (no Debian e no Ubuntu).


Sair do venv: `deactivate`
Voltar ao projeto:

```
cd tcc-repo-scripts
.venv\Scripts\Activate.ps1        # Windows
source .venv/bin/activate         # Linux
```

Se só for usar a interface, as três primeiras dependências do `requirements.txt` bastam
(`pip install ollama httpx cryptography`). As outras são dos experimentos.

### 3. Preparar a LLM

**Opção A: na própria máquina.** Instale o Ollama e baixe pelo menos um modelo.

- Windows: baixe o instalador em https://ollama.com/download. Depois de instalado, o Ollama fica rodando em segundo
  plano (o ícone aparece perto do relógio).
- Linux:
  ```
  curl -fsSL https://ollama.com/install.sh | sh
  ```
  O instalador cria um serviço que deixa o Ollama rodando. Se ele não estiver rodando, abra outro terminal e use
  `ollama serve`.

Depois, nos dois sistemas:

```
ollama pull gemma3:4b      # cerca de 3 GB
ollama list                # confere os modelos baixados
```

**Opção B: num servidor de LLM.** Não há nada para instalar. Só confira se o seu computador alcança o servidor,
trocando `<endereço do servidor>` pelo início da URL (por exemplo, `http://endereco:porta`):

```
curl.exe <endereço do servidor>/api/version      # Windows (PowerShell)
curl <endereço do servidor>/api/version          # Linux
```

A resposta deve ser parecida com `{"version":"0.40.18"}`. O servidor de LLM que usamos no TCC tem os 4 modelos do
benchmark no servidor (gemma3:4b, ministral-3:8b, gemma2:9b e granite4.1:8b) e o juiz (gemma3:12b).

### 4. Rodar

Com o venv ativo, os comandos são os mesmos no Windows e no Linux. **Rode tudo a partir da raiz do repositório**
(a pasta `tcc-repo-scripts`). As saídas são gravadas em pastas relativas a ela (`saidas_txt/`, `saidas_benchmark/`,
`saidas_benchmark_servidor/`, `experimento_chave/saidas/`).

A interface e o benchmark no servidor recebem o argumento `--llm`, que diz onde a LLM roda: `--llm local` ou
`--llm servidor <URL>`. A URL é a do servidor de LLM, por exemplo `http://endereco:porta/api/generate`. O código
guarda só o começo dela (`http://endereco:porta`) e manda para lá todos os pedidos.

| O que rodar | LLM na própria máquina (opção A) | LLM num servidor (opção B) |
|---|---|---|
| Interface web do P4 | `python interface/interface.py --llm local` | `python interface/interface.py --llm servidor <URL>` |
| Benchmark no servidor | `python experimentos/benchmark_servidor/benchmark_servidor.py --llm local` | `python experimentos/benchmark_servidor/benchmark_servidor.py` |

Sem o `--llm`, a interface pergunta onde rodar a LLM e, se for num servidor, pede a URL. O benchmark no servidor usa
um servidor por padrão e pede a URL ao começar (ou recebe com `--llm servidor <URL>`). Para os benchmarks, o argumento
da fase (`gerar`, `julgar`, `relatorio`) vem antes dos outros, por exemplo
`python experimentos/benchmark_servidor/benchmark_servidor.py gerar --estrategias P0`.

Os outros scripts usam o Ollama da própria máquina:

```
python estegano/p0_token/linha_de_comando.py                    # teste do P0 pela linha de comando
python experimentos/experimento_senha/teste_chave.py --rapido   # experimento com senha (teste rápido)
python experimentos/benchmark/benchmark_modelos.py --rapido     # benchmark (teste rápido)
python experimentos/benchmark/benchmark_modelos.py              # benchmark completo (cerca de 67 h)
python experimentos/benchmark/graficos_benchmark.py             # gráficos a partir de saidas_benchmark/
```

O modelo do TCC 1 está como era. Só mudamos o import do script de teste, para ele rodar de dentro da própria pasta:
`cd modelo_inicial_tcc1` e `python modelo_estegano_ollama_tcc1.py`.

### Interface

A interface é uma página web servida por um pequeno servidor em Python. Ao abrir, ela faz duas perguntas, que também
podem vir como argumentos:

| Pergunta | Opções | Argumento |
|---|---|---|
| Onde rodar a LLM? | Ollama deste computador, ou um servidor de LLM (a interface pede a URL) | `--llm local` ou `--llm servidor <URL>` |
| Onde abrir a página? | Só neste computador (`http://127.0.0.1:8765`, abre o navegador), ou servidor público (porta 80, aceita acessos de fora) | `--web local` ou `--web publico` |

Outros argumentos: `--porta` muda a porta, `--sem-navegador` não abre a página e `--prefixo` muda o prefixo aceito
no modo público. Sem terminal (por exemplo, como serviço) e sem argumentos, vale `--llm local --web local`. Para
encerrar, use Ctrl+C.

A página não mostra a URL do servidor de LLM. No modo público, o terminal também não mostra nada ao abrir. Só aparece uma mensagem se a LLM não responder.

A página tem três abas:
- **Codificar:** escolha o modelo, o tema, o tipo e o gênero textual, a mensagem e a senha. O texto gerado pode ser
  copiado, e as palavras escondidas podem ser destacadas;
- **Histórico:** os resultados salvos em `saidas_txt/`, com a senha usada;
- **Decodificar:** cole o texto e informe a senha.

### Publicar num servidor

Para deixar a página aberta a quem estiver de fora, como em `https://bsi.cefet-rj.br/esteganografia/`, rode a
interface com `--web publico` numa máquina Linux. A página responde tanto em `/` quanto em `/esteganografia/`, então
funciona com qualquer configuração do proxy que repassa o endereço público para a máquina.

**Atenção:** no modo público, a aba Histórico mostra a todos os textos, as mensagens e as senhas já geradas.

Instalação e teste, como root, numa máquina Debian ou Ubuntu:

```
apt install -y python3-venv
git clone https://github.com/vitoroliveiracg/tcc-repo-scripts.git /opt/esteganografia
cd /opt/esteganografia
python3 -m venv .venv
.venv/bin/pip install ollama httpx cryptography
.venv/bin/python interface/interface.py --llm servidor <URL> --web publico --porta 8080   # teste; Ctrl+C para sair
```

Para deixar rodando na porta 80, mesmo depois de reiniciar a máquina, use o serviço do systemd. Ele roda o programa
com um usuário próprio, sem login, que só grava em `saidas_txt/`. A URL do servidor de LLM fica fora do repositório,
no arquivo `/etc/esteganografia.env`, que só o root lê:

```
echo "LLM_URL=<URL>" > /etc/esteganografia.env && chmod 600 /etc/esteganografia.env
useradd --system --no-create-home --shell /usr/sbin/nologin esteganografia
mkdir -p /opt/esteganografia/saidas_txt && chown esteganografia: /opt/esteganografia/saidas_txt
cp /opt/esteganografia/implantacao/esteganografia.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now esteganografia
systemctl status esteganografia      # estado
journalctl -u esteganografia -f      # log
```

Para atualizar: `git -C /opt/esteganografia pull` e `systemctl restart esteganografia`. Para trocar o servidor de LLM,
edite `/etc/esteganografia.env` e reinicie o serviço.

### Pedidos simultâneos

O P4 faz vários pedidos de opções de frase para cada palavra. Com `--paralelo 2` na interface (ou `paralelo=2` na
biblioteca), ele manda 2 de cada vez. Na nossa máquina, isso só compensou quando o modelo cabia inteiro na placa de
vídeo (veja `docs/decisoes.md`), por isso o padrão é 1. Para o Ollama processar os 2 pedidos juntos, ele precisa da
variável de ambiente `OLLAMA_NUM_PARALLEL=2`. No Windows, onde testamos, crie a variável no usuário e reabra o Ollama.

### Usar a biblioteca

```python
from estegano import EsteganografiaComSenha, decodificar, endereco_llm, posicao_maxima

est = EsteganografiaComSenha("gemma3:4b", "P4")      # ou host=endereco_llm("servidor", "<URL>"), para um servidor
texto = est.codificar("projeto aprovado", "minha-senha", "Tecnologia", "Narrativo", "Conto")
print(decodificar(texto, "minha-senha", posicao_maxima("P4")))   # projeto aprovado
```

A decodificação precisa saber a versão usada, porque o P4 sorteia posições de 3 a 80 e as outras, de 3 a 20.

O P4 não diferencia maiúsculas de minúsculas. A palavra fica em minúsculas no meio da frase e ganha a inicial
maiúscula quando abre uma frase. Por isso, a mensagem decodificada volta sempre em minúsculas ("Reunião na
Biblioteca" volta como "reunião na biblioteca").
